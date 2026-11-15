"""Literature-aligned, independent PyTorch implementations for DPPIN.

This is NOT an execution of original authors' code or a weight-by-weight port.
Architecture-specific semantics follow primary papers; link head, fixed-node
feature processing, sampled VGRNN reconstruction, and forecasting loss are
benchmark adaptations. See MODEL_CARD.md and docs/MODEL_CONCORDANCE.md.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

# GATGRU and GATGRUPhase are *new, explicitly composite baselines*, not TGAT.
# GConvGRU follows the gated Chebyshev graph-recurrent design of Seo et al.
IMPLEMENTATION_VERSION = "literature_v3_3.2_cycle_holdout_v1"
# Main sweep: seven literature architectures + three controls that separate the sources of
# information (same features, decoder, loss and training):
#   ExprMLP      expression history + phase only (decoder edge weight set to 0): no graph at all
#   ExprEdgeMLP  ExprMLP + current edge weight w_uv(t) in the decoder, no message passing
#   GCNGRUNoTopo GCNGRU with every snapshot's edges removed (self-loops only): same architecture,
#                parameters and inputs as GCNGRU minus message passing
MODEL_NAMES = ("ExprMLP", "ExprEdgeMLP", "GCNGRUNoTopo", "GCNGRU", "GConvGRU", "GATGRU",
               "EvolveGCNO", "EvolveGCNH", "DySAT", "VGRNN")
# Optional ablation, NOT in the main sweep: every model already receives phase features,
# so GATGRUPhase is only meaningful with --features history.
EXTRA_MODELS = ("GATGRUPhase",)
ALL_MODELS = MODEL_NAMES + EXTRA_MODELS
# Encoders whose output at t cannot depend on snapshots before t, by design of the method.
HISTORY_FREE = ("ExprMLP", "ExprEdgeMLP", "EvolveGCNO")


class Graph:
    """Undirected snapshot. Loop-normalized adjacency for spatial GCN and Cheb."""
    def __init__(self, edge_pairs, n: int, device):
        e = torch.as_tensor(edge_pairs, dtype=torch.long, device=device).reshape(-1, 2)
        if (e < 0).any() or (e >= n).any():
            raise ValueError("Node index out of bounds")
        self.pairs = e
        self.n = n
        nodes = torch.arange(n, device=device)
        self.src = torch.cat((e[:, 0], e[:, 1], nodes))
        self.dst = torch.cat((e[:, 1], e[:, 0], nodes))
        deg = torch.bincount(self.dst, minlength=n).float().clamp_min(1.)
        self.norm = (deg[self.src] * deg[self.dst]).rsqrt()
        # Chebyshev filters use the original graph without added self loops.
        self.cheb_src = torch.cat((e[:,0],e[:,1]))
        self.cheb_dst = torch.cat((e[:,1],e[:,0]))
        cheb_degree = torch.bincount(self.cheb_dst,minlength=n).float()
        self.active = cheb_degree > 0          # proteins with >= 1 edge at t (EvolveGCN-H mask)
        cheb_degree = cheb_degree.clamp_min(1.)
        self.cheb_norm = (cheb_degree[self.cheb_src] * cheb_degree[self.cheb_dst]).rsqrt()


def aggregate(x, g):
    out = torch.zeros_like(x)
    out.index_add_(0, g.dst, x[g.src] * g.norm.unsqueeze(-1))
    return out


def chebyshev_shift(x,g):
    # Scaled symmetrically normalized Laplacian L_hat=L-I ~ -D^-1/2 A D^-1/2.
    out=torch.zeros_like(x)
    out.index_add_(0,g.cheb_dst, x[g.cheb_src] * g.cheb_norm.unsqueeze(-1))
    return -out


class GCN(nn.Module):
    """Kipf/Welling normalized A+I convolution."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, g):
        return self.linear(aggregate(x, g))


class GAT(nn.Module):
    """Multi-head neighborhood attention of Velickovic et al. (2018)."""
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.0):
        super().__init__()
        if out_dim % heads:
            raise ValueError("out_dim must be divisible by heads")
        self.heads, self.channels, self.dropout = heads, out_dim // heads, dropout
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, self.channels))
        self.att_dst = nn.Parameter(torch.empty(heads, self.channels))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x, g):
        h = self.linear(x).view(g.n, self.heads, self.channels)
        s = F.leaky_relu((h[g.src] * self.att_src).sum(-1) +
                         (h[g.dst] * self.att_dst).sum(-1), negative_slope=0.2)
        maximum = s.new_full((g.n, self.heads), -torch.inf)
        maximum.scatter_reduce_(0, g.dst[:, None].expand(-1, self.heads),
                                s, reduce='amax', include_self=True)
        e = torch.exp(s - maximum[g.dst])
        d = torch.zeros_like(maximum)
        d.index_add_(0, g.dst, e)
        attention = e / d[g.dst].clamp_min(1e-12)
        attention = F.dropout(attention, p=self.dropout, training=self.training)
        out = h.new_zeros(h.shape)
        out.index_add_(0, g.dst, h[g.src] * attention.unsqueeze(-1))
        return out.reshape(g.n, -1) + self.bias


class NoGraphMLP(nn.Module):
    """Control: identical node features and decoder, no message passing, no recurrence."""
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())

    def forward(self, graphs, x, times):
        return self.net(x[times[-1]]), x.new_tensor(0.)


class GCNGRU(nn.Module):
    """Benchmark-defined *GCN then node-wise GRU*; not GConvGRU."""
    def __init__(self, in_dim, hidden, kind='gcn', phase_gate=False):
        super().__init__()
        self.hidden = hidden
        self.spatial = GCN(in_dim, hidden) if kind == 'gcn' else GAT(in_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.phase = nn.Linear(2, hidden) if phase_gate else None

    def forward(self, graphs, x, times):
        h = x.new_zeros((x.shape[1], self.hidden))
        for graph, t in zip(graphs, times):
            z = F.relu(self.spatial(x[t], graph))
            if self.phase is not None:
                phase = x.new_tensor([math.sin(2*math.pi*t/12), math.cos(2*math.pi*t/12)])
                z = z + self.phase(phase)[None, :]
            h = self.gru(z, h)
        return h, x.new_tensor(0.)


class ChebyshevConv(nn.Module):
    """K-order Chebyshev graph convolution, lambda_max approximated by 2."""
    def __init__(self, in_dim, out_dim, K=2):
        super().__init__()
        if K < 2: raise ValueError('K must be >=2')
        self.linears = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=False) for _ in range(K)])
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, g):
        # For sym-normalized Laplacian L=I-A_norm, scaled L ~= L-I = -A_norm.
        terms = [x, chebyshev_shift(x,g)]
        for _ in range(2, len(self.linears)):
            terms.append(2 * chebyshev_shift(terms[-1],g) - terms[-2])
        return sum(m(h) for m, h in zip(self.linears, terms)) + self.bias


class GConvGRU(nn.Module):
    """Graph-convolutional gates, unlike the GCN->GRU pipeline."""
    def __init__(self, in_dim, hidden, K=2):
        super().__init__()
        self.hidden = hidden
        self.zx, self.zh = ChebyshevConv(in_dim,hidden,K), ChebyshevConv(hidden,hidden,K)
        self.rx, self.rh = ChebyshevConv(in_dim,hidden,K), ChebyshevConv(hidden,hidden,K)
        self.hx, self.hh = ChebyshevConv(in_dim,hidden,K), ChebyshevConv(hidden,hidden,K)

    def forward(self, graphs, x, times):
        h = x.new_zeros((x.shape[1],self.hidden))
        for g,t in zip(graphs,times):
            z = torch.sigmoid(self.zx(x[t],g)+self.zh(h,g))
            r = torch.sigmoid(self.rx(x[t],g)+self.rh(h,g))
            c = torch.tanh(self.hx(x[t],g)+self.hh(r*h,g))
            h = z*h + (1-z)*c
        return h,x.new_tensor(0.)


class MatrixGate(nn.Module):
    """Original EvolveGCN matrix-GRU gates (not independent column GRUs)."""
    def __init__(self, rows, cols):
        super().__init__()
        self.W = nn.Parameter(torch.empty(rows,rows))
        self.U = nn.Parameter(torch.empty(rows,rows))
        self.bias = nn.Parameter(torch.zeros(rows,cols))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.U)

    def forward(self, inputs, state):
        return self.W @ inputs + self.U @ state + self.bias


class MatrixGRUCell(nn.Module):
    def __init__(self, rows, cols):
        super().__init__()
        self.update = MatrixGate(rows,cols)
        self.reset = MatrixGate(rows,cols)
        self.candidate = MatrixGate(rows,cols)

    def forward(self, weights, inputs):
        z = torch.sigmoid(self.update(inputs,weights))
        r = torch.sigmoid(self.reset(inputs,weights))
        proposed = torch.tanh(self.candidate(inputs, r*weights))
        return (1-z)*weights + z*proposed


class TopKPooling(nn.Module):
    """EvolveGCN-H parameter evolution context: selected NODE feature rows."""
    def __init__(self, feat_dim, k):
        super().__init__()
        self.k = k
        self.scorer = nn.Parameter(torch.empty(feat_dim,1))
        nn.init.xavier_uniform_(self.scorer)

    def forward(self, features, active=None):
        scores = (features @ self.scorer).squeeze(-1) / self.scorer.norm().clamp_min(1e-12)
        take = min(self.k, features.shape[0])
        if active is not None and not bool(active.any()):
            # empty snapshot: no protein is present, so there is nothing to summarise
            # (the official code assumes this never happens). Feed a zero summary.
            return features.new_zeros((features.shape[1], self.k))
        masked = scores if active is None else scores.masked_fill(~active, -torch.inf)
        vals, ids = torch.topk(masked, take, sorted=True)
        ids = ids[torch.isfinite(vals)]          # official code: only nodes present at t
        if len(ids) < self.k:                    # official pad_with_last_val
            ids = torch.cat((ids,ids[-1:].expand(self.k-len(ids))))
        return (features[ids] * torch.tanh(scores[ids]).unsqueeze(-1)).T


class EvolveLayer(nn.Module):
    """Original H: TopK features -> matrix GRU; O: weights -> matrix GRU."""
    def __init__(self, rows, cols, kind):
        super().__init__()
        self.kind = kind
        self.W0 = nn.Parameter(torch.empty(rows,cols))
        nn.init.xavier_uniform_(self.W0)
        self.cell = MatrixGRUCell(rows,cols)
        self.pool = TopKPooling(rows,cols) if kind=='H' else None

    def forward(self, graphs, seq):
        W = self.W0
        next_seq = []
        for g, h in zip(graphs,seq):
            incoming = self.pool(h, g.active) if self.pool is not None else W
            W = self.cell(W,incoming)
            next_seq.append(F.relu(aggregate(h,g) @ W))
        return next_seq


class EvolveGCN(nn.Module):
    """Two-layer H/O parameter-evolving GCN per Pareja et al., AAAI 2020."""
    def __init__(self,in_dim,hidden,kind='O'):
        super().__init__()
        assert kind in ('O','H')
        self.layer1 = EvolveLayer(in_dim,hidden,kind)
        self.layer2 = EvolveLayer(hidden,hidden,kind)

    def forward(self,graphs,x,times):
        seq = [x[t] for t in times]
        seq = self.layer1(graphs,seq)
        seq = self.layer2(graphs,seq)
        return seq[-1],x.new_tensor(0.)


class DySAT(nn.Module):
    """Structural GAT + causal temporal self-attention, adapted supervised head.

    Original DySAT trains unsupervised embeddings; this version trains directly
    for next-step BCE using the shared decoder. Positional indices are relative.
    """
    def __init__(self,in_dim,hidden,max_window=35):
        super().__init__()
        self.structural1 = GAT(in_dim,hidden,heads=4)
        self.structural2 = GAT(hidden,hidden,heads=4)
        self.position = nn.Embedding(max_window,hidden)
        self.attention = nn.MultiheadAttention(hidden,4,batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden,2*hidden),nn.ReLU(),nn.Linear(2*hidden,hidden))
        self.last_mask = None

    def forward(self,graphs,x,times):
        if len(times)>self.position.num_embeddings:
            raise ValueError('Attention window exceeds max_window')
        snapshots = []
        for g,t in zip(graphs,times):
            snapshots.append(F.elu(self.structural2(F.elu(self.structural1(x[t],g)),g)))
        z = torch.stack(snapshots,dim=1)
        # End-aligned positions: every task's newest observation uses same slot.
        pos = torch.arange(self.position.num_embeddings-len(times),
                           self.position.num_embeddings,device=x.device)
        z = z + self.position(pos).unsqueeze(0)
        k = z.shape[1]
        mask = torch.triu(torch.ones(k,k,dtype=torch.bool,device=x.device),diagonal=1)
        self.last_mask = mask
        a,_ = self.attention(z,z,z,attn_mask=mask,need_weights=False)
        h = self.norm1(z+a)
        h = self.norm2(h+self.ff(h))
        return h[:,-1,:],x.new_tensor(0.)


class VGRNN(nn.Module):
    """Hajiramezanali et al. (NeurIPS 2019), following the official VGraphRNN code:
    prior p(Z_t|h_{t-1}) = MLP(h_{t-1}); posterior q(Z_t|X_t,A_t,h_{t-1}) = GCN([phi_x(X_t)||h_{t-1}]);
    recurrence h_t = graph-GRU([phi_x(X_t)||phi_z(Z_t)], A_t, h_{t-1}) with GCN gates;
    per-step KL(q||p) + sampled inner-product reconstruction of A_t.
    E_{t+1} is predicted from the prior mean given h_t (the official prediction setting).
    The shared next-step decoder and sampled reconstruction are DPPIN adaptations.
    """
    def __init__(self,in_dim,hidden):
        super().__init__()
        self.hidden=hidden
        self.phi_x = nn.Sequential(nn.Linear(in_dim,hidden),nn.ReLU())
        self.phi_z = nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU())
        self.prior = nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU())
        self.prior_mu = nn.Linear(hidden,hidden)
        self.prior_logsd = nn.Linear(hidden,hidden)
        self.enc_shared = GCN(hidden*2,hidden)
        self.enc_mu = GCN(hidden,hidden)
        self.enc_logsd = GCN(hidden,hidden)
        # graph-GRU (official graph_gru_gcn): every gate transform is a GCN
        self.gz_x, self.gz_h = GCN(hidden*2,hidden), GCN(hidden,hidden)
        self.gr_x, self.gr_h = GCN(hidden*2,hidden), GCN(hidden,hidden)
        self.gh_x, self.gh_h = GCN(hidden*2,hidden), GCN(hidden,hidden)
        self.recon_max_edges = 128

    def graph_gru(self,inp,h,g):
        z=torch.sigmoid(self.gz_x(inp,g)+self.gz_h(h,g))
        r=torch.sigmoid(self.gr_x(inp,g)+self.gr_h(h,g))
        c=torch.tanh(self.gh_x(inp,g)+self.gh_h(r*h,g))
        return z*h+(1-z)*c

    def reconstruction(self,z,g):
        # Pairwise Bernoulli reconstruction of A_t, using a sampled ELBO.
        # Negative pairs are not in the observed graph, and do not use A_(t+1).
        if not self.training or g.pairs.numel()==0:
            return z.new_zeros(())
        pos = g.pairs
        if len(pos)>self.recon_max_edges:
            pos=pos[torch.randperm(len(pos),device=z.device)[:self.recon_max_edges]]
        codes = (g.pairs[:,0]*g.n+g.pairs[:,1]).sort().values
        num=len(pos)
        neg = z.new_empty((0,2),dtype=torch.long)
        for _ in range(4):
            p = torch.randint(g.n,(num*3,2),device=z.device)
            uv = p.sort(dim=1).values
            good=uv[:,0]!=uv[:,1]
            good &= ~torch.isin(uv[:,0]*g.n+uv[:,1],codes)
            uv=uv[good]
            if len(uv): neg=torch.cat((neg,uv[:max(0,num-len(neg))]),dim=0)
            if len(neg)>=num:break
        positives = (z[pos[:,0]]*z[pos[:,1]]).sum(-1)/math.sqrt(z.shape[-1])
        posloss=F.binary_cross_entropy_with_logits(positives,torch.ones_like(positives))
        if not len(neg):return posloss
        negatives=(z[neg[:,0]]*z[neg[:,1]]).sum(-1)/math.sqrt(z.shape[-1])
        return .5*(posloss+F.binary_cross_entropy_with_logits(negatives,torch.zeros_like(negatives)))

    def forward(self,graphs,x,times):
        h=x.new_zeros((x.shape[1],self.hidden))
        kl_terms,recon_terms=[],[]
        for g,t in zip(graphs,times):
            phi=self.phi_x(x[t])
            prior=self.prior(h)
            pm=self.prior_mu(prior)
            pls=self.prior_logsd(prior).clamp(-6.,6.)
            enc=F.relu(self.enc_shared(torch.cat((phi,h),dim=-1),g))
            qm=self.enc_mu(enc,g)
            qls=self.enc_logsd(enc,g).clamp(-6.,6.)
            # Gaussian KL: posterior || history-conditioned prior.
            kl=(pls-qls+0.5*((2*qls).exp()+(qm-pm).square())/((2*pls).exp())-.5).mean()
            kl_terms.append(kl)
            z=qm+torch.randn_like(qm)*qls.exp() if self.training else qm
            recon_terms.append(self.reconstruction(z,g))
            h=self.graph_gru(torch.cat((phi,self.phi_z(z)),dim=-1),h,g)
        self.last_kl=torch.stack(kl_terms).mean()
        self.last_reconstruction=torch.stack(recon_terms).mean()
        # prior mean of Z_{t+1} given h_t: uses information up to t only
        return self.prior_mu(self.prior(h)),self.last_kl


class SymmetricDecoder(nn.Module):
    """Shared benchmark decoder for undirected edges; not paper-specific."""
    def __init__(self,hidden):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2*hidden+1,hidden),nn.ReLU(),nn.Linear(hidden,1))

    def forward(self,z,pairs,weights):
        a,b=z[pairs[:,0]],z[pairs[:,1]]
        return self.net(torch.cat((torch.abs(a-b),a*b,weights[:,None]),-1)).flatten()


class LinkModel(nn.Module):
    def __init__(self,name,hidden=64,in_dim=14,kl_weight=.01,recon_weight=.1,
                 backend='independent'):
        super().__init__()
        if backend not in ('independent', 'author'):
            raise ValueError(f'Unknown backend: {backend}')
        self.backend = backend
        if backend == 'author':
            from .reference_backends import make_author_encoder
            self.encoder = make_author_encoder(name, in_dim, hidden)
        elif name in ('ExprMLP','ExprEdgeMLP'):self.encoder=NoGraphMLP(in_dim,hidden)
        elif name in ('GCNGRU','GCNGRUNoTopo'):self.encoder=GCNGRU(in_dim,hidden)
        elif name=='GConvGRU':self.encoder=GConvGRU(in_dim,hidden)
        elif name=='GATGRU':self.encoder=GCNGRU(in_dim,hidden,kind='gat')
        elif name=='GATGRUPhase':self.encoder=GCNGRU(in_dim,hidden,kind='gat',phase_gate=True)
        elif name=='EvolveGCNO':self.encoder=EvolveGCN(in_dim,hidden,'O')
        elif name=='EvolveGCNH':self.encoder=EvolveGCN(in_dim,hidden,'H')
        elif name=='DySAT':self.encoder=DySAT(in_dim,hidden)
        elif name=='VGRNN':self.encoder=VGRNN(in_dim,hidden)
        else:raise ValueError(name)
        self.decoder=SymmetricDecoder(hidden)
        self.use_edge_weight = name != 'ExprMLP'
        self.mask_topology = name == 'GCNGRUNoTopo'
        self._empty = {}
        self.kl_weight=kl_weight
        self.recon_weight=recon_weight

    def _edgeless(self, g):
        key = (g.n, str(g.pairs.device))
        if key not in self._empty:
            self._empty[key] = Graph(g.pairs.new_zeros((0, 2)), g.n, g.pairs.device)
        return self._empty[key]

    def forward(self,graphs,x,times,pairs,weights):
        if self.mask_topology:
            graphs = [self._edgeless(g) for g in graphs]
        if not self.use_edge_weight:
            weights = torch.zeros_like(weights)
        z,kl=self.encoder(graphs,x,times)
        auxiliary=x.new_zeros(())
        if isinstance(self.encoder,VGRNN):
            auxiliary=self.kl_weight*kl+self.recon_weight*self.encoder.last_reconstruction
        return self.decoder(z,pairs,weights),auxiliary
