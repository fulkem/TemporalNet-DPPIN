#!/usr/bin/env python3
"""Predeclared paired comparisons; the 12 datasets are the units of replication.

For each graph construction separately:
  1. every method vs the REFERENCE BASELINE, chosen as the non-oracle baseline with the
     highest mean *validation* AP (never chosen on test results);
  2. decomposition of where predictive information comes from (same features/decoder/loss):
       edge-state value     = ExprEdgeMLP - ExprMLP          (current edge weight w_uv(t))
       message-passing value= GCNGRU      - GCNGRUNoTopo     (same architecture, edges removed)
       graph-model gain     = each GNN    - ExprEdgeMLP      (all graph-model machinery)
Across constructions with IDENTICAL targets and candidates:
  3. input-construction sensitivity = AP(original inputs) - AP(hybrid inputs).
     Original and hybrid use identical targets. This contrast does NOT isolate
     look-ahead because causal and original rules also differ.
Each row: mean paired difference, 95 % dataset-bootstrap interval, wins, Wilcoxon p.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from dppin.protocol import PROTOCOL_ID
import numpy as np

CONTROLS = ('ExprEdgeMLP', 'ExprMLP')
GNNS = ('GCNGRU', 'GConvGRU', 'GATGRU', 'EvolveGCNO', 'EvolveGCNH', 'DySAT', 'VGRNN')


def load(root, universe='static_all', network='causal'):
    """Return per[dataset][method] -> list of test APs, and baseline validation APs."""
    root = Path(root) / universe
    per = defaultdict(lambda: defaultdict(list))
    val = defaultdict(lambda: defaultdict(list))
    for f in sorted(root.glob('*/*/*/result.json')):
        r = json.loads(f.read_text())
        if r.get('protocol', {}).get('id') != PROTOCOL_ID:
            raise ValueError(f'Mismatched cycle-held-out protocol: {f}')
        if r.get('network_mode') != network:
            raise ValueError(f'Mixed graph constructions ({r.get("network_mode")} != {network}): {f}')
        if r.get('universe', r.get('config', {}).get('universe')) != universe:
            raise ValueError(f'Mixed candidate universes: {f}')
        if r['summary']['mean_AP'] is not None:
            per[r['dataset']][r['model']].append(float(r['summary']['mean_AP']))
        if r.get('seed') is None and r.get('validation_AP') is not None and not r.get('non_forecast'):
            val[r['model']][r['dataset']].append(float(r['validation_AP']))
    return per, val


def select_reference(val):
    """Non-oracle baseline with the highest mean validation AP over datasets."""
    if not val:
        raise ValueError('No baseline validation APs found (run baseline-batch with v3.2)')
    means = {m: np.mean([np.mean(v) for v in d.values()]) for m, d in val.items()}
    return max(means, key=means.get)


def _wilcoxon(d):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return float('nan')
    d = np.asarray(d)
    return float('nan') if len(d) < 2 or np.allclose(d, 0) else float(wilcoxon(d).pvalue)


def paired(a, b, label, rng, reps=10000, extra=None):
    """a, b: dict dataset -> list of APs. Differences of seed means, paired by dataset."""
    ds = sorted(set(a) & set(b))
    if not ds:
        return None
    diff = np.array([np.mean(a[d]) - np.mean(b[d]) for d in ds])
    boot = diff[rng.integers(0, len(diff), size=(reps, len(diff)))].mean(axis=1)
    row = {'comparison': label, 'datasets': len(ds),
           'mean_AP': float(np.mean([np.mean(a[d]) for d in ds])),
           'mean_AP_difference': float(diff.mean()),
           'paired_dataset_bootstrap_CI_lower': float(np.quantile(boot, .025)),
           'paired_dataset_bootstrap_CI_upper': float(np.quantile(boot, .975)),
           'wins': f'{int((diff > 0).sum())}/{len(ds)}', 'wilcoxon_p': _wilcoxon(diff)}
    row.update(extra or {})
    return row


def by_model(per, model):
    return {d: v[model] for d, v in per.items() if model in v}


def compare(root, universe='static_all', reference='rule_seasonal_soft', reps=10000, seed=123,
            network='causal'):
    """Every method vs one reference within one construction (kept for scripting/tests)."""
    per, _ = load(root, universe, network)
    models = sorted(set().union(*(set(x) for x in per.values()))) if per else []
    if reference not in models:
        raise ValueError(f'Reference {reference} missing under {Path(root) / universe}')
    rng = np.random.default_rng(seed)
    rows = []
    for model in models:
        if model in (reference, 'oracle_expression'):
            continue
        r = paired(by_model(per, model), by_model(per, reference), f'{model} - {reference}', rng, reps)
        if r:
            sds = [np.std(v[model], ddof=1) for v in per.values() if model in v and len(v[model]) > 1]
            r.update({'network': network, 'model': model, 'reference': reference,
                      'seeds_min': min(len(v[model]) for v in per.values() if model in v),
                      'mean_within_dataset_seed_sd': float(np.mean(sds)) if sds else None})
            rows.append(r)
    return rows


def analyse(results_root, universe='static_all', networks=('original', 'causal', 'hybrid'), reps=10000, seed=123):
    rng = np.random.default_rng(seed)
    loaded, rows = {}, []
    for net in networks:
        if (Path(results_root) / net / universe).exists():
            loaded[net] = load(Path(results_root) / net, universe, net)
    for net, (per, val) in loaded.items():
        ref = select_reference(val)
        methods = sorted(set().union(*(set(x) for x in per.values())) - {ref, 'oracle_expression'})
        for m in methods:
            r = paired(by_model(per, m), by_model(per, ref), f'{m} - {ref}', rng, reps,
                       {'network': net, 'table': 'vs_reference', 'reference_selected_on_validation': ref})
            if r: rows.append(r)
        decomposition = [('edge-state value', 'ExprEdgeMLP', 'ExprMLP'),
                         ('message-passing value', 'GCNGRU', 'GCNGRUNoTopo')]
        decomposition += [(f'graph-model gain {g}', g, 'ExprEdgeMLP') for g in GNNS]
        for label, a, b in decomposition:
            r = paired(by_model(per, a), by_model(per, b), f'{a} - {b}', rng, reps,
                       {'network': net, 'table': 'decomposition', 'quantity': label})
            if r: rows.append(r)
    if 'original' in loaded and 'hybrid' in loaded:
        po, ph = loaded['original'][0], loaded['hybrid'][0]
        methods = sorted(set().union(*(set(x) for x in po.values())) & set().union(*(set(x) for x in ph.values())))
        for m in methods:
            if m == 'oracle_expression':
                continue
            r = paired(by_model(po, m), by_model(ph, m), f'{m}: original inputs - causal inputs', rng, reps,
                       {'network': 'original vs hybrid (same targets)', 'table': 'input_construction', 'quantity': m})
            if r: rows.append(r)
    return rows


def _fmt(r):
    return (f"{r['mean_AP_difference']:+.3f} [{r['paired_dataset_bootstrap_CI_lower']:+.3f}, "
            f"{r['paired_dataset_bootstrap_CI_upper']:+.3f}] wins {r['wins']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results-root', default='results_cycle_holdout', help='contains <network>/<universe>/...')
    p.add_argument('--universe', choices=['static_all', 'historical'], default='static_all')
    p.add_argument('--networks', default='original,causal,hybrid')
    p.add_argument('--output', default='results_cycle_holdout/paired_comparisons.csv')
    a = p.parse_args()
    rows = analyse(a.results_root, a.universe, tuple(a.networks.split(',')))
    if not rows:
        raise ValueError('No paired results yet')
    path = Path(a.output); path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print(f'Wrote {len(rows)} paired comparisons to {path}')
    for table in ('vs_reference', 'decomposition', 'input_construction'):
        sub = [r for r in rows if r['table'] == table]
        if not sub:
            continue
        print(f'\n== {table} (mean paired AP difference, 95% dataset bootstrap) ==')
        for r in sub:
            ref = f" (reference chosen on validation: {r['reference_selected_on_validation']})" if table == 'vs_reference' else ''
            print(f"{r['network']:<34} {r['comparison']:<46} {_fmt(r)}{ref}")


if __name__ == '__main__':
    main()
