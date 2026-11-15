"""Explicit *research ports* of the DySAT/VGRNN paper objectives.

Not original-author binaries and NOT numerically certified replicas.  These
ports are opt-in, separate from the matched supervised baseline encoders.
The source is described in PAPER_OBJECTIVES.md.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from .models import DySAT, VGRNN, SymmetricDecoder

PORT_MODELS = ('DySAT', 'VGRNN')
PORT_VERSION = 'dysat-skipgram-vgrnn-elbo-port-v1'


def _undirected_codes(pairs, n):
    if not len(pairs):
        return pairs.new_empty((0,), dtype=torch.long)
    e = torch.sort(pairs, dim=1).values
    return (e[:, 0] * n + e[:, 1]).unique()


def negative_non_edges(g, count, device, *, max_rounds=24):
    """Sample *nonedges* with rejection; never use future target labels.

    Uniform among unordered nonedge pairs (with replacement). A dense graph
    triggers a clear error instead of introducing false negatives.
    """
    if count == 0:
        return torch.empty((0, 2), device=device, dtype=torch.long)
    n = g.n
    existing = _undirected_codes(g.pairs, n)
    free = n * (n - 1) // 2 - existing.numel()
    if free <= 0:
        raise ValueError('Cannot sample negatives from complete graph')
    found = []
    remaining = count
    for _ in range(max_rounds):
        trial = torch.randint(n, (max(32, remaining * 4), 2), device=device)
        trial = torch.sort(trial, dim=-1).values
        codes = trial[:, 0] * n + trial[:, 1]
        keep = (trial[:, 0] != trial[:, 1]) & ~torch.isin(codes, existing)
        valid = trial[keep][:remaining]
        if len(valid):
            found.append(valid)
            remaining -= len(valid)
        if remaining == 0:
            break
    if remaining:
        # No full adjacency materialization on large graphs; deterministic
        # valid fallback if sparse rejection failed unexpectedly.
        for u in range(n):
            if remaining == 0:
                break
            v = torch.arange(u + 1, n, device=device)
            ok = ~torch.isin(u * n + v, existing)
            available = v[ok]
            if len(available):
                taken = available[:remaining]
                found.append(torch.stack((torch.full_like(taken, u), taken), dim=-1))
                remaining -= len(taken)
    if remaining:
        raise RuntimeError('Negative sampling exhausted unexpectedly')
    return torch.cat(found, dim=0)


class DySATPaperPort(nn.Module):
    """DySAT attention encoder + skip-gram edge-context objective.

    Unsupervised stage sees only first-cycle *input* graph snapshots.
    Positive contexts are drawn from random walks over *observed* G_t;
    negatives are sampled nonedges. Walk length, context window and sampling
    differ from the authors' TensorFlow pipeline; not exact numerical parity.
    The downstream head is trained in a separate stage with frozen encoder.
    """
    def __init__(self, in_dim, hidden, *, negatives_per_positive=2):
        super().__init__()
        self.encoder = DySAT(in_dim, hidden, max_window=12)
        self.decoder = SymmetricDecoder(hidden)
        self.negatives_per_positive = negatives_per_positive

    def embed(self, graphs, x, times):
        return self.encoder(graphs, x, times)[0]

    @staticmethod
    def random_walk_contexts(g, *, max_positive=1024, walks_per_node=2, walk_length=5, context_window=2):
        """Skip-gram contexts from first-cycle observed-graph walks only."""
        if not len(g.pairs):
            return g.pairs
        adjacency = [[] for _ in range(g.n)]
        for u, v in g.pairs.detach().cpu().tolist():
            adjacency[u].append(v); adjacency[v].append(u)
        active = [u for u, neighbors in enumerate(adjacency) if neighbors]
        # Random selection without replacement for initial walk vertices.
        order = torch.randperm(len(active)).tolist()
        pos=[]
        for index in order:
            u=active[index]
            for _ in range(walks_per_node):
                walk=[u]
                for _ in range(walk_length - 1):
                    neighbors=adjacency[walk[-1]]
                    if not neighbors:break
                    walk.append(neighbors[torch.randint(len(neighbors), (1,)).item()])
                for i,a in enumerate(walk):
                    for j in range(max(0,i-context_window),min(len(walk),i+context_window+1)):
                        b=walk[j]
                        if i!=j and a!=b:
                            pos.append((a,b))
                            if len(pos)==max_positive:
                                return torch.tensor(pos, dtype=torch.long, device=g.pairs.device)
        return (torch.tensor(pos, dtype=torch.long, device=g.pairs.device)
                if pos else g.pairs[:0])

    def context_loss(self, graphs, x, times, *, max_positive=1024):
        g = graphs[-1]
        if len(g.pairs) == 0:
            return self.embed(graphs, x, times).sum() * 0
        pos = self.random_walk_contexts(g, max_positive=max_positive)
        z = self.embed(graphs, x, times)
        if not len(pos):
            return z.sum() * 0
        nneg = self.negatives_per_positive * len(pos)
        neg = negative_non_edges(g, nneg, z.device) if nneg else pos[:0]
        p = (z[pos[:, 0]] * z[pos[:, 1]]).sum(-1) / math.sqrt(z.shape[-1])
        loss = F.softplus(-p).mean()
        if len(neg):
            q = (z[neg[:, 0]] * z[neg[:, 1]]).sum(-1) / math.sqrt(z.shape[-1])
            loss = loss + F.softplus(q).mean()
        return loss

    def forward(self, graphs, x, times, pairs, weights):
        z = self.embed(graphs, x, times)
        # Common DPPIN task head, not the original author's downstream logistic reg.
        return self.decoder(z, pairs, weights)


class VGRNNPaperPort(nn.Module):
    """VGRNN variational graph-likelihood objective + prior forecast.

    Uses original-paper conditional prior/posterior, graph recurrent gates,
    Bernoulli inner-product graph decoder and unweighted KL (beta=1).
    Full-nonedge likelihood is approximated by importance-weighted MC;
    this is NOT the official full-adjacency likelihood implementation.
    """
    def __init__(self, in_dim, hidden, *, negatives_per_step=2048, positives_per_step=1024):
        super().__init__()
        self.core = VGRNN(in_dim, hidden)
        self.negatives_per_step = negatives_per_step
        self.positives_per_step = positives_per_step

    def _adjacency_nll(self, z, g):
        num_pairs = g.n * (g.n - 1) // 2
        if num_pairs == 0:
            return z.sum() * 0
        pos_all = g.pairs
        m = len(pos_all)
        p = pos_all
        if m > self.positives_per_step:
            p = p[torch.randperm(m, device=z.device)[:self.positives_per_step]]
        logits_pos = ((z[p[:, 0]] * z[p[:, 1]]).sum(-1) if len(p) else z[:0, 0])
        # Unbiased per-pair estimator of full Bernoulli NLL in expectation.
        pos_term = F.softplus(-logits_pos).mean() * (m / num_pairs) if m else z.sum() * 0
        absent = num_pairs - m
        if absent:
            neg = negative_non_edges(g, min(self.negatives_per_step, absent), z.device)
            logits_neg = (z[neg[:, 0]] * z[neg[:, 1]]).sum(-1)
            neg_term = F.softplus(logits_neg).mean() * (absent / num_pairs)
        else:
            neg_term = z.sum() * 0
        return pos_term + neg_term

    def process_history(self, graphs, x, times, *, objective=False):
        c = self.core
        h = x.new_zeros((x.shape[1], c.hidden))
        kls, likelihoods = [], []
        for g, t in zip(graphs, times):
            phi = c.phi_x(x[t]); p = c.prior(h)
            pm, pls = c.prior_mu(p), c.prior_logsd(p).clamp(-6., 6.)
            enc = F.relu(c.enc_shared(torch.cat((phi, h), -1), g))
            qm = c.enc_mu(enc, g)
            qls = c.enc_logsd(enc, g).clamp(-6., 6.)
            if objective:
                # KL per node, summed over latent dimensions, normalized by N.
                kl = (pls - qls + 0.5 * ((2 * qls).exp() + (qm - pm).square()) /
                      (2 * pls).exp() - 0.5).sum(-1).mean()
                z = qm + torch.randn_like(qm) * qls.exp()
                nll = self._adjacency_nll(z, g)
                kls.append(kl)
                likelihoods.append(nll)
            else:
                # Posterior is allowed for *observed* G_t to update h_t;
                # NEVER use q_{t+1} when scoring target G_{t+1}.
                z = qm
            h = c.graph_gru(torch.cat((phi, c.phi_z(z)), dim=-1), h, g)
        next_prior = c.prior_mu(c.prior(h))
        if objective:
            return next_prior, torch.stack(kls).mean(), torch.stack(likelihoods).mean()
        return next_prior, None, None

    def elbo_loss(self, graphs, x, times):
        _, kl, nll = self.process_history(graphs, x, times, objective=True)
        return kl + nll, {'KL': kl.detach(), 'reconstruction': nll.detach()}

    def forward(self, graphs, x, times, pairs, weights):
        prior_mu, _, _ = self.process_history(graphs, x, times, objective=False)
        return (prior_mu[pairs[:, 0]] * prior_mu[pairs[:, 1]]).sum(-1)
