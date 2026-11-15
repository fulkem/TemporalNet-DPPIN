"""v3.2: the three controls isolate what they claim to; hybrid separates inputs from targets;
no model can see anything after t; EvolveGCN-H handles an empty snapshot."""
import numpy as np
import pytest
import torch
from dppin.models import Graph, LinkModel, MODEL_NAMES, ALL_MODELS, TopKPooling
from dppin.data import Dataset, FIRST_SOURCE
from dppin.candidates import build
from dppin.baselines import scores

N, F_IN = 20, 14


def rgraph(rng, m=40):
    s = set()
    while len(s) < m:
        u, v = rng.choice(N, 2, replace=False); s.add((min(u, v), max(u, v)))
    return np.array(sorted(s))


def run(m, gs, x, ts, pairs, w):
    m.eval()
    with torch.no_grad():
        return m(gs, x, ts, pairs, w)[0]


def setup(seed=0):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    gs = [Graph(rgraph(rng), N, "cpu") for _ in range(3)]
    return rng, gs, torch.randn(36, N, F_IN), torch.tensor([[0, 1], [2, 5], [3, 9]])


def test_exprmlp_ignores_graph_and_edge_weight():
    rng, gs, x, p = setup(1)
    m = LinkModel("ExprMLP", hidden=16, in_dim=F_IN)
    a = run(m, gs, x, [20, 21, 22], p, torch.tensor([.9, .0, .5]))
    b = run(m, [Graph(rgraph(rng), N, "cpu") for _ in range(3)], x, [20, 21, 22], p, torch.tensor([.0, .7, .1]))
    assert torch.allclose(a, b)


def test_expredgemlp_uses_edge_weight_but_not_topology():
    rng, gs, x, p = setup(2)
    m = LinkModel("ExprEdgeMLP", hidden=16, in_dim=F_IN)
    w = torch.tensor([.9, .0, .5])
    a = run(m, gs, x, [20, 21, 22], p, w)
    assert torch.allclose(a, run(m, [Graph(rgraph(rng), N, "cpu") for _ in range(3)], x, [20, 21, 22], p, w))
    assert not torch.allclose(a, run(m, gs, x, [20, 21, 22], p, torch.tensor([.0, .7, .1])))


def test_gcngru_notopo_ignores_edges_but_keeps_recurrence():
    rng, gs, x, p = setup(3)
    w = torch.tensor([.4, .0, .2])
    masked = LinkModel("GCNGRUNoTopo", hidden=16, in_dim=F_IN)
    full = LinkModel("GCNGRU", hidden=16, in_dim=F_IN); full.load_state_dict(masked.state_dict())
    a = run(masked, gs, x, [20, 21, 22], p, w)
    assert torch.allclose(a, run(masked, [Graph(rgraph(rng), N, "cpu") for _ in range(3)], x, [20, 21, 22], p, w))
    x2 = x.clone(); x2[20] += 3.
    assert not torch.allclose(a, run(masked, gs, x2, [20, 21, 22], p, w))      # still recurrent
    assert not torch.allclose(a, run(full, gs, x, [20, 21, 22], p, w))         # same weights, edges matter


@pytest.mark.parametrize("name", ALL_MODELS)
def test_no_model_reads_after_t(name):
    _, gs, x, p = setup(4)
    m = LinkModel(name, hidden=16, in_dim=F_IN)
    a = run(m, gs, x, [20, 21, 22], p, torch.tensor([.3, 0., .6]))
    x2 = x.clone(); x2[23:] = torch.randn(13, N, F_IN) * 10
    assert torch.allclose(a, run(m, gs, x2, [20, 21, 22], p, torch.tensor([.3, 0., .6])))


def test_topk_empty_snapshot_gives_zero_summary():
    pool = TopKPooling(4, 3)
    out = pool(torch.randn(10, 4), torch.zeros(10, dtype=torch.bool))
    assert out.shape == (4, 3) and torch.count_nonzero(out) == 0
    m = LinkModel("EvolveGCNH", hidden=8, in_dim=F_IN)
    empty = Graph(np.zeros((0, 2), dtype=np.int64), N, "cpu")
    assert torch.isfinite(run(m, [empty, empty], torch.randn(36, N, F_IN), [12, 13], torch.tensor([[0, 1]]), torch.zeros(1))).all()


def _hybrid(n=6):
    rng = np.random.default_rng(5)
    keys = np.array([i * n + j for i in range(n) for j in range(i + 1, n)])
    targets = [{int(k): .5 for k in keys if rng.random() < .4} for _ in range(36)]
    inputs = [{int(k): .9 for k in keys if rng.random() < .4} for _ in range(36)]
    X = rng.uniform(1, 9, (36, n))
    return Dataset("h", np.arange(n), np.array([str(i) for i in range(n)]), X, targets, "", keys, "hybrid", inputs)


def test_hybrid_labels_from_targets_inputs_from_input_graphs():
    d = _hybrid(); n = d.n
    for uni in ("static_all", "historical"):
        c = build(d, 20, universe=uni)
        keys = c.pairs[:, 0] * n + c.pairs[:, 1]
        assert all(int(l) == (int(k) in d.edges[21]) for k, l in zip(keys, c.labels))
        assert all(w == d.inputs[20].get(int(k), 0.) for k, w in zip(keys, c.weights))
        assert all(cur == (int(k) in d.inputs[20]) for k, cur in zip(keys, c.is_current))
    c = build(d, 20, universe="static_all")
    pers = scores(d, 20, c, "persistence"); keys = c.pairs[:, 0] * n + c.pairs[:, 1]
    assert all(s == float(int(k) in d.inputs[20]) for k, s in zip(keys, pers))


def test_first_training_source_is_uniform():
    assert FIRST_SOURCE == 2
