"""Interventions on DPPIN's EXPRESSION-TO-EDGE generator, not GNN scores.

Scientifically distinct questions:
  published: original cycle-wide activity + original centered/2-point Pearson
  corr_forecast: SAME cycle-wide activities; future-needed PCC expression is
                 replaced by a causal linear extrapolation (past observations).
                 This holds original activity fixed, and therefore is NOT a
                 deployable causal pipeline: the activities still use the cycle.
  activity_online: online activity threshold + original correlation.  This
                 retains PCC's future information and isolates one component.
  both_forecast: online threshold and causal-extrapolated PCC; does not read
                 expression after the source timestamp, but has changed the
                 original generator and is not equivalent to rolling-backward3.
  causal_rolling: actual study's rolling activity + backward3 correlation.

The audit measures pairwise input-graph changes at identical timestamps and
static PPI universes. It does not identify a causal effect on model AP or
independently measured biological interactions.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from .data import Dataset
from .rules import activity, causal_activity, causal_scores, signed_pearson

CONDITIONS = ('published', 'corr_forecast', 'activity_online', 'both_forecast', 'causal_rolling')


def _projected_expression_at(S: np.ndarray, t: int) -> np.ndarray:
    """Linear one-step extrapolation using only observations <= t."""
    if t == 0:
        return S[t].astype(np.float64)
    return (2 * S[t].astype(np.float64) - S[t-1].astype(np.float64))


def _pearson_with_projected_future(S: np.ndarray, t: int, u, v) -> np.ndarray:
    """Same original PCC windows; substitute the unknown t+1 when needed.

    NOTE: correlation windows at cycle ends use only [t-1,t], no substitution.
    """
    if t % 12 == 11:
        return signed_pearson(S, t, u, v)
    S_limited = S.copy()
    S_limited[t+1] = _projected_expression_at(S, t)
    return signed_pearson(S_limited, t, u, v)


def scored_conditions(S: np.ndarray, t: int, pairs: np.ndarray) -> dict[str, np.ndarray]:
    """Return deterministic generator scores for identical candidate pairs.

    Requires the *whole* S only for published/activity_online cases with known
    future expression. Never use published or activity_online as causal inputs.
    """
    S = np.asarray(S, dtype=np.float64)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if S.shape[0] != 36 or not 0 <= t < 36:
        raise ValueError('Expected 36 timestamps and valid t')
    u, v = pairs[:, 0], pairs[:, 1]
    original_activity = activity(S)[t]
    online_activity = causal_activity(S, t)
    published_r = signed_pearson(S, t, u, v)
    projected_r = _pearson_with_projected_future(S, t, u, v)

    def scores(a, r):
        return a[u] * a[v] * np.where(r >= .5, r, 0.)

    return {
        'published': scores(original_activity, published_r),
        'corr_forecast': scores(original_activity, projected_r),
        'activity_online': scores(online_activity, published_r),
        'both_forecast': scores(online_activity, projected_r),
        'causal_rolling': causal_scores(S, t, pairs),
    }


def audit_dataset(dataset: Dataset) -> list[dict]:
    """Original static PPI pairs; all 36 snapshots, including boundary phases."""
    if dataset.static_keys is None:
        raise ValueError('Expected original static-PPI universe')
    keys = np.asarray(dataset.static_keys, dtype=np.int64)
    if not len(keys):
        raise ValueError('Empty static PPI')
    pairs = np.stack((keys // dataset.n, keys % dataset.n), axis=1)
    rows = []
    # Published targets must be available in either 'original' or 'hybrid'.
    # Causal graphs are not compared with their own labels as if published.
    if dataset.network_mode == 'causal':
        raise ValueError('Audit the original or hybrid dataset, not causal targets')
    for t in range(36):
        masks = {name: values > 0 for name, values in
                 scored_conditions(dataset.expression, t, pairs).items()}
        published = masks['published']
        expected = np.fromiter((int(k in dataset.edges[t]) for k in keys), dtype=np.int8) > 0
        if not np.array_equal(published, expected):
            raise ValueError(f'{dataset.name}: reconstructed published edges differ at t={t}')
        for name in CONDITIONS:
            predicted = masks[name]
            overlap = int(np.count_nonzero(published & predicted))
            union = int(np.count_nonzero(published | predicted))
            rows.append({
                'dataset': dataset.name, 'source_sha256': dataset.source_hash,
                't': t, 'cycle': t // 12 + 1, 'phase': t % 12,
                'condition': name, 'is_online': name in ('both_forecast', 'causal_rolling'),
                'n_static_pairs': len(keys), 'n_published_edges': int(published.sum()),
                'n_condition_edges': int(predicted.sum()), 'intersection': overlap,
                'symmetric_difference': int(np.count_nonzero(published ^ predicted)),
                'jaccard_with_published': float(overlap/union) if union else 1.,
                'published_recall': float(overlap/published.sum()) if published.any() else float('nan'),
            })
    return rows


def write_report(datasets: list[Dataset], output: str | Path) -> int:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with path.open('w', newline='') as file:
        writer = None
        for data in datasets:
            rows = audit_dataset(data)
            if writer is None:
                writer = csv.DictWriter(file, rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            total += len(rows)
    return total
