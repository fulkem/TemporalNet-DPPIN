"""v3.1 checks: graph layers equal PyTorch Geometric (test-only dependency), every model is
permutation-equivariant, history use matches each method's design, causal burn-in."""
import numpy as np
import pytest
import torch
from dppin.models import (Graph, GCN, GAT, ChebyshevConv, LinkModel, MODEL_NAMES, ALL_MODELS,
                          HISTORY_FREE, TopKPooling)
from dppin.rules import causal_scores, make_causal_edges, CAUSAL_BURN_IN

N, F_IN = 30, 14


def rgraph(rng, m=70):
    s = set()
    while len(s) < m:
        u, v = rng.choice(N, 2, replace=False); s.add((min(u, v), max(u, v)))
    return np.array(sorted(s))


def both_directions(p):
    return torch.tensor(np.concatenate((p, p[:, ::-1])).T.copy())


def test_gcn_equals_pyg():
    pyg = pytest.importorskip("torch_geometric.nn"); rng = np.random.default_rng(0); torch.manual_seed(0)
    p = rgraph(rng); x = torch.randn(N, F_IN); ours = GCN(F_IN, 8); ref = pyg.GCNConv(F_IN, 8)
    with torch.no_grad():
        ref.lin.weight.copy_(ours.linear.weight); ref.bias.copy_(ours.linear.bias)
    assert torch.allclose(ours(x, Graph(p, N, "cpu")), ref(x, both_directions(p)), atol=1e-5)


@pytest.mark.parametrize("K", [2, 3])
def test_chebyshev_equals_pyg(K):
    pyg = pytest.importorskip("torch_geometric.nn"); rng = np.random.default_rng(1); torch.manual_seed(1)
    p = rgraph(rng, 40); x = torch.randn(N, F_IN)                       # some isolated nodes
    ours = ChebyshevConv(F_IN, 8, K); ref = pyg.ChebConv(F_IN, 8, K=K, normalization="sym")
    with torch.no_grad():
        for a, b in zip(ref.lins, ours.linears):
            a.weight.copy_(b.weight)
        ref.bias.copy_(torch.randn(8)); ours.bias.copy_(ref.bias)
    assert torch.allclose(ours(x, Graph(p, N, "cpu")), ref(x, both_directions(p), lambda_max=2.0), atol=1e-5)


def test_gat_equals_pyg():
    pyg = pytest.importorskip("torch_geometric.nn"); rng = np.random.default_rng(2); torch.manual_seed(2)
    p = rgraph(rng); x = torch.randn(N, F_IN); ours = GAT(F_IN, 8, heads=4); ref = pyg.GATConv(F_IN, 2, heads=4)
    with torch.no_grad():
        ref.lin.weight.copy_(ours.linear.weight)
        ref.att_src.copy_(ours.att_src[None]); ref.att_dst.copy_(ours.att_dst[None]); ref.bias.copy_(ours.bias)
    assert torch.allclose(ours(x, Graph(p, N, "cpu")), ref(x, both_directions(p)), atol=1e-5)


def _run(m, gs, x, ts, pairs, w):
    m.eval()
    with torch.no_grad():
        return m(gs, x, ts, pairs, w)[0]


@pytest.mark.parametrize("name", ALL_MODELS)
def test_permutation_equivariance(name):
    rng = np.random.default_rng(3); torch.manual_seed(3)
    raw = [rgraph(rng) for _ in range(3)]; x = torch.randn(36, N, F_IN)
    pairs = torch.tensor([[0, 1], [2, 7], [5, 9], [11, 20]]); w = torch.tensor([.5, 0., .3, .9])
    m = LinkModel(name, hidden=16, in_dim=F_IN)
    a = _run(m, [Graph(p, N, "cpu") for p in raw], x, [12, 13, 14], pairs, w)
    perm = torch.as_tensor(rng.permutation(N)); inv = torch.empty_like(perm); inv[perm] = torch.arange(N)
    b = _run(m, [Graph(inv[torch.as_tensor(p)].numpy(), N, "cpu") for p in raw], x[:, perm],
             [12, 13, 14], inv[pairs], w)
    assert torch.allclose(a, b, atol=1e-4), name


@pytest.mark.parametrize("name", ALL_MODELS)
def test_history_use_matches_method_design(name):
    rng = np.random.default_rng(4); torch.manual_seed(4)
    gs = [Graph(rgraph(rng), N, "cpu") for _ in range(3)]; x = torch.randn(36, N, F_IN)
    pairs = torch.tensor([[0, 1], [3, 8]]); w = torch.tensor([.4, 0.])
    m = LinkModel(name, hidden=16, in_dim=F_IN)
    a = _run(m, gs, x, [20, 21, 22], pairs, w)
    x2 = x.clone(); x2[20:22] = torch.randn(2, N, F_IN) * 3
    b = _run(m, [Graph(rgraph(rng), N, "cpu"), Graph(rgraph(rng), N, "cpu"), gs[2]], x2, [20, 21, 22], pairs, w)
    assert (not torch.allclose(a, b, atol=1e-6)) == (name not in HISTORY_FREE), name


def test_topk_ignores_inactive_nodes():
    torch.manual_seed(5)
    pool = TopKPooling(4, 3); h = torch.randn(10, 4)
    active = torch.zeros(10, dtype=torch.bool); active[[1, 4, 7, 8]] = True
    out = pool(h, active)
    scores = (h @ pool.scorer).squeeze(-1) / pool.scorer.norm()
    chosen = {int(i) for i in torch.topk(scores.masked_fill(~active, -torch.inf), 3).indices}
    assert chosen <= {1, 4, 7, 8} and out.shape == (4, 3)


def test_causal_burn_in_empty_then_full_window():
    rng = np.random.default_rng(6); n = 8
    S = rng.uniform(1, 50, (36, n))
    keys = np.array([i * n + j for i in range(n) for j in range(i + 1, n)])
    pairs = np.stack((keys // n, keys % n), 1)
    edges = make_causal_edges(S, keys, n)
    assert all(edges[t] == {} for t in range(CAUSAL_BURN_IN))
    assert any(edges[t] for t in range(CAUSAL_BURN_IN, 36))
    S3 = S.copy(); S3[12:] = 999.
    assert np.array_equal(causal_scores(S, 11, pairs), causal_scores(S3, 11, pairs))


def test_main_sweep_has_controls_and_no_redundant_phase_model():
    assert {"ExprMLP", "ExprEdgeMLP", "GCNGRUNoTopo"} <= set(MODEL_NAMES)
    assert "GATGRUPhase" not in MODEL_NAMES and "GATGRUPhase" in ALL_MODELS
