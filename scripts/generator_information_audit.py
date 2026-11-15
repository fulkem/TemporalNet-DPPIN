#!/usr/bin/env python3
"""CPU-only third-cycle AP sensitivity to original DPPIN input-graph construction.

Uses ONLY the original DPPIN target at t+1 and the identical static PPI pairs.
It scores a candidate with the *current* graph-at-t edge weight produced by:
 - published: original cycle-wide activity and centered Pearson (includes future)
 - corr_forecast: original activity + projected future Pearson (partial oracle)
 - activity_online: causal activity + original Pearson (partial oracle)
 - both_forecast: causal activity + projected future Pearson (available at t)
 - causal_rolling: causal activity + backward three-point Pearson (available at t)

The audit also measures whether the original seasonal-rule baseline
benefits from its current-edge-weight tie breaker; the expression forecast
itself is constrained to observations through t.

The changing inputs are not trained models. The two partial oracle interventions
retain future expression in their other component. Changing the construction
formula can also change AP, so these comparisons do not identify a causal effect
of future-information leakage. No model training, checkpoints or Slurm jobs.
"""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from dppin.candidates import build
from dppin.construction_audit import CONDITIONS, scored_conditions
from dppin.data import NAMES, load
from dppin.evaluation import average_precision
from dppin.protocol import PROTOCOL_ID, TEST_SOURCES
from dppin.rules import generated_scores, seasonal_forecast

ACCESS = {
    "published": "uses_full_cycle_future",
    "corr_forecast": "activity_uses_full_cycle_future",
    "activity_online": "correlation_uses_future",
    "both_forecast": "uses_only_past_observed_and_forecast_future",
    "causal_rolling": "uses_only_past_observed",
}


def rows_for_dataset(d):
    if d.network_mode != 'original':
        raise ValueError('Use original processed dataset: all evaluated target graphs must be original')
    if d.protocol_id != PROTOCOL_ID:
        raise ValueError(f'Expected {PROTOCOL_ID}, got {d.protocol_id}')
    if d.static_keys is None or not len(d.static_keys):
        raise ValueError(f'{d.name}: empty static candidate universe')
    result = []
    for t in TEST_SOURCES:
        candidates = build(d, t, universe='static_all')
        y = candidates.labels
        # No-positive transitions have undefined AP; record NaN explicitly
        # rather than silently reporting a misleading zero.
        s = scored_conditions(d.expression, t, candidates.pairs)
        # Stop rather than give an invalid reference comparison if processed
        # published inputs and our generator differ on the original candidates.
        if not np.allclose(s['published'], candidates.weights, atol=1e-4, rtol=1e-4):
            raise ValueError(f'{d.name} t={t}: published generator weights do not match stored input')
        # Audit the existing soft seasonal-rule baseline too. It adds a tiny
        # current-edge-weight tie break, which can change AP on tied scores;
        # original current weights are not prospectively observable.
        forecast = seasonal_forecast(d.expression, t)
        seasonal_raw = generated_scores(forecast, t+1, candidates.pairs, soft=True)
        seasonal_no_weight_ap = average_precision(y, seasonal_raw)
        seasonal_with_weight_ap = average_precision(y, seasonal_raw + 1e-6 * candidates.weights)
        current_mask = s['published'] > 0
        published_ap = average_precision(y, s['published'])
        for condition in CONDITIONS:
            scores = s[condition]
            mask = scores > 0
            union = int(np.count_nonzero(current_mask | mask))
            candidate_ap = average_precision(y, scores)
            result.append({
                'protocol_id': PROTOCOL_ID,
                'dataset': d.name,
                'source_hash': d.source_hash,
                'source_t': t,
                'target_t': t + 1,
                'phase': t % 12,
                'condition': condition,
                'future_access': ACCESS[condition],
                'n_candidates': len(y),
                'positives': int(np.count_nonzero(y)),
                'prevalence': float(y.mean()),
                'current_graph_edges': int(np.count_nonzero(current_mask)),
                'condition_graph_edges': int(np.count_nonzero(mask)),
                'jaccard_current': float(np.count_nonzero(current_mask & mask) / union) if union else 1.0,
                'AP_current_input_for_next_original_target': candidate_ap,
                'AP_published_current_input': published_ap,
                'delta_AP_vs_published': candidate_ap - published_ap,
                'seasonal_soft_AP_no_edge_weight_tiebreak': seasonal_no_weight_ap,
                'seasonal_soft_AP_existing_edge_weight_tiebreak': seasonal_with_weight_ap,
                'seasonal_edge_weight_tiebreak_delta_AP': seasonal_with_weight_ap - seasonal_no_weight_ap,
            })
    return result


def dataset_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['dataset'], r['condition'])].append(r)
    output = []
    for (dataset, condition), items in sorted(groups.items()):
        if len(items) != len(TEST_SOURCES):
            raise ValueError(f'Incomplete evaluation for {dataset}/{condition}')
        ap = np.asarray([r['AP_current_input_for_next_original_target'] for r in items], dtype=float)
        delta = np.asarray([r['delta_AP_vs_published'] for r in items], dtype=float)
        ap_valid, delta_valid = ap[np.isfinite(ap)], delta[np.isfinite(delta)]
        tiebreak = np.asarray([r['seasonal_edge_weight_tiebreak_delta_AP'] for r in items], dtype=float)
        tiebreak_valid = tiebreak[np.isfinite(tiebreak)]
        output.append({
            'dataset': dataset,
            'condition': condition,
            'future_access': ACCESS[condition],
            'n_test_transitions': len(items),
            'n_valid_AP_transitions': int(len(ap_valid)),
            'mean_AP': float(ap_valid.mean()) if len(ap_valid) else float('nan'),
            'mean_delta_AP_vs_published': float(delta_valid.mean()) if len(delta_valid) else float('nan'),
            'mean_jaccard_current': float(np.mean([r['jaccard_current'] for r in items])),
            'mean_seasonal_tiebreak_delta_AP': float(tiebreak_valid.mean()) if len(tiebreak_valid) else float('nan'),
        })
    return output


def _write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed', default='data/processed_cycle_holdout_original',
                   help='Existing original processed *.npz files (never causal target datasets)')
    p.add_argument('--output', default='results_cycle_holdout/generator_information_audit.csv')
    p.add_argument('--summary-output', default='results_cycle_holdout/generator_information_summary.csv')
    a = p.parse_args(argv)
    rows=[]
    for name in NAMES:
        dataset=load(Path(a.processed) / f'{name}.npz')
        new = rows_for_dataset(dataset)
        rows.extend(new)
        print(f'{name}: {len(new)} diagnostic rows', flush=True)
    expected=len(NAMES)*len(TEST_SOURCES)*len(CONDITIONS)
    if len(rows)!=expected:
        raise RuntimeError(f'Expected {expected} rows, got {len(rows)}')
    overview=dataset_summary(rows)
    _write(a.output, rows)
    _write(a.summary_output, overview)
    print(f'Wrote {len(rows)} step-level rows to {a.output}')
    print(f'Wrote {len(overview)} dataset-level rows to {a.summary_output}')
    print('These are fixed-target input-graph scores, not GNN AP or a leakage-causality estimate.')


if __name__ == '__main__':
    main()
