"""Opt-in *author-source* graph encoders (no silent approximation fallback).

EvolveGCN directly instantiates GRCU layers from IBM's egcn_h.py/egcn_o.py.
GConvGRU directly instantiates PyTorch Geometric Temporal's GConvGRU cell.
Other encoders are deliberately unavailable in author mode until their
original objectives and inference have been faithfully integrated.

The DPPIN decoder and supervised objective remain TASK ADAPTATIONS even when
an original encoder is used. Do not call the complete pipeline an original
training-method reproduction.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

SUPPORTED = frozenset({'EvolveGCNH', 'EvolveGCNO', 'GConvGRU'})
ROOT = Path(__file__).resolve().parents[2]


def reference_dir():
    return Path(os.getenv('TEMPORALNET_REFERENCE_ROOT', str(ROOT / 'references' / 'upstream'))).expanduser().resolve()


def repo_commit(path):
    try:
        return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def author_provenance(model):
    """Stable source version for checkpoint validation (or fails loudly)."""
    if model not in SUPPORTED:
        raise NotImplementedError(f'No verified author backend for {model}; use --backend independent')
    if model.startswith('EvolveGCN'):
        path = reference_dir() / 'EvolveGCN'
        if not (path / 'egcn_h.py').is_file() or not (path / 'egcn_o.py').is_file():
            raise FileNotFoundError(f'Missing IBM EvolveGCN source at {path}; run scripts/fetch_reference_sources.sh')
        revision = repo_commit(path)
        if not revision:
            raise RuntimeError(f'Cannot identify immutable IBM EvolveGCN revision at {path}')
        lock=ROOT/'references'/'author_revisions.json'
        if lock.is_file():
            import json
            locked=json.loads(lock.read_text()).get('EvolveGCN')
            if locked != revision:
                raise RuntimeError(f'IBM source revision {revision} differs from recorded {locked}; '
                                   're-fetch or deliberately refresh the revision lock')
        return {'backend': 'author', 'model_source': 'IBM/EvolveGCN', 'revision': revision}
    # Importing the PyG Temporal package root eagerly imports unrelated
    # recurrent modules (including EvolveGCNO, which imports torch_sparse).
    # Some HPC systems have glibc older than the torch_sparse wheel expects.
    # GConvGRU's *unmodified installed source* only imports torch + PyG ChebConv.
    # Record distribution version and the precise installed file hash without
    # executing the package __init__.py. This is NOT a reimplementation.
    try:
        from importlib.metadata import distribution, version
        import hashlib
        dist = distribution('torch-geometric-temporal')
        source = Path(dist.locate_file('torch_geometric_temporal/nn/recurrent/gconv_gru.py'))
        if not source.is_file():
            raise FileNotFoundError(f'Installed official GConvGRU module missing: {source}')
        return {'backend': 'author', 'model_source': 'torch_geometric_temporal',
                'revision': version('torch-geometric-temporal'),
                'pyg_version': version('torch-geometric'),
                'gconvgru_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    except (ImportError, ModuleNotFoundError, FileNotFoundError) as exc:
        raise RuntimeError('GConvGRU reference backend requires installed PyG '+
                           'and torch-geometric-temporal with its gconv_gru.py source. '+
                           'Do not force incompatible torch_sparse binaries on this cluster.') from exc


def _load_module(file_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load original source from {file_path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_ibm_grcu(kind):
    """Load the official module from disk without shadowing the project's imports.

    The archived author code uses an unqualified `import utils as u`, so it is
    loaded under a temporary isolated sys.modules entry and then restored.
    """
    assert kind in ('H', 'O')
    path = reference_dir() / 'EvolveGCN'
    author_provenance('EvolveGCN' + kind)
    previous = sys.modules.get('utils')
    try:
        sys.modules['utils'] = _load_module(path / 'utils.py', '_temporalnet_ibm_utils')
        source = _load_module(path / f'egcn_{kind.lower()}.py', f'_temporalnet_ibm_egcn_{kind.lower()}')
    finally:
        if previous is None:
            sys.modules.pop('utils', None)
        else:
            sys.modules['utils'] = previous
    return source.GRCU


def normalized_adjacency(g, dtype):
    """Sparse normalized (A+I), identical connectivity contract to independent GCN.

    IBM's GRCU expects a prepared adjacency; our task adapter supplies the
    same symmetric normalized snapshot used throughout DPPIN. This is not an
    assertion that preprocessing matches the IBM paper's dataset.
    """
    indices = torch.stack((g.dst, g.src))
    return torch.sparse_coo_tensor(indices, g.norm.to(dtype), (g.n, g.n),
                                   device=g.pairs.device, dtype=dtype).coalesce()


class _ZeroActiveTopK(nn.Module):
    """Original IBM TopK except for an empty snapshot, unsupported upstream.

    DPPIN has empty initial snapshots. Returning zero context (not inventing
    active proteins) is the only changed mathematical case; it is disclosed.
    """
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, node_embs, mask):
        if not torch.isfinite(mask).any():
            return node_embs.new_zeros((node_embs.shape[1], self.original.k))
        return self.original(node_embs, mask)


class AuthorEvolveGCN(nn.Module):
    """Use both IBM GRCU layers directly; DPPIN node inputs/decoder are shared."""
    def __init__(self, in_dim, hidden, kind):
        super().__init__()
        grcu = load_ibm_grcu(kind)
        self.kind = kind
        self.layer1 = grcu(SimpleNamespace(in_feats=in_dim, out_feats=hidden, activation=F.relu))
        self.layer2 = grcu(SimpleNamespace(in_feats=hidden, out_feats=hidden, activation=F.relu))
        if kind == 'H':
            for layer in (self.layer1, self.layer2):
                cell = layer.evolve_weights
                cell.choose_topk = _ZeroActiveTopK(cell.choose_topk)

    def forward(self, graphs, x, times):
        adj = [normalized_adjacency(g, x.dtype) for g in graphs]
        seq = [x[t] for t in times]
        if self.kind == 'H':
            masks = [torch.where(g.active, 0., -torch.inf).to(dtype=x.dtype).view(-1, 1)
                     for g in graphs]
            # GRCU.forward(A_list, node_embs_list, mask_list)
            seq = self.layer1(adj, seq, masks)
            seq = self.layer2(adj, seq, masks)
        else:
            # GRCU.forward(A_list, node_embs_list)
            seq = self.layer1(adj, seq)
            seq = self.layer2(adj, seq)
        return seq[-1], x.new_zeros(())


def load_installed_gconvgru():
    """Load the actual published GConvGRU cell, bypassing irrelevant package imports.

    PGT's package __init__ eagerly loads EvolveGCNO, whose torch_sparse import
    fails on old-glibc clusters. The standalone upstream GConvGRU implementation
    depends on torch_geometric.nn.ChebConv, which supports native PyTorch ops.
    This path never edits or copies its equations. A real numerical parity
    check is still required before use for training.
    """
    author_provenance('GConvGRU')
    from importlib.metadata import distribution
    # Ensure ChebConv itself can be imported without broken optional extensions.
    try:
        from torch_geometric.nn import ChebConv  # noqa: F401
    except Exception as exc:
        raise RuntimeError('PyG ChebConv failed to import; remove incompatible '+
                           'torch-scatter/torch-sparse optional wheels before retrying') from exc
    installed = distribution('torch-geometric-temporal').locate_file(
        'torch_geometric_temporal/nn/recurrent/gconv_gru.py')
    return _load_module(installed, '_temporalnet_installed_official_gconvgru').GConvGRU


class AuthorGConvGRU(nn.Module):
    """Official library recurrent cell, not a reimplementation of its gates."""
    def __init__(self, in_dim, hidden, K=2):
        super().__init__()
        author_provenance('GConvGRU')
        GConvGRU = load_installed_gconvgru()
        self.cell = GConvGRU(in_dim, hidden, K=K, normalization='sym')
        self.hidden = hidden

    def forward(self, graphs, x, times):
        h = None
        for g, t in zip(graphs, times):
            pairs = g.pairs
            edge_index = torch.cat((pairs, pairs[:, [1, 0]]), dim=0).T.contiguous()
            h = self.cell(x[t], edge_index, edge_weight=None, H=h)
        return h, x.new_zeros(())


def make_author_encoder(name, in_dim, hidden):
    author_provenance(name)   # fail before constructing any results
    if name == 'GConvGRU':
        return AuthorGConvGRU(in_dim, hidden)
    return AuthorEvolveGCN(in_dim, hidden, name[-1])
