#!/usr/bin/env python3
"""Cycle-held-out per-transition report with explicitly separated candidate universes.

Historical and static_all candidate evaluations solve different tasks and cannot
be silently mixed. Real duplicate configurations within one universe still fail.
"""
import argparse
import csv
import json
from pathlib import Path

from dppin.protocol import PROTOCOL_ID, TEST_SOURCES


def result_universe(record, file_path):
    """Resolve universe from baseline, neural and paper-port result formats."""
    universe = (record.get('universe')
                or record.get('config', {}).get('universe')
                or record.get('protocol', {}).get('candidate_rule'))
    if universe not in ('static_all', 'historical'):
        raise ValueError(f'Missing/unknown candidate universe in {file_path}: {universe!r}')
    return universe


def rows(roots, universe='static_all'):
    if universe not in ('static_all', 'historical', 'all'):
        raise ValueError(f'Invalid universe: {universe}')
    seen = set()
    for root in roots:
        for f in sorted(Path(root).rglob('result.json')):
            r = json.loads(f.read_text())
            p = r.get('protocol', {})
            if p.get('id') != PROTOCOL_ID:
                raise ValueError(f'Wrong protocol: {f}')
            u = result_universe(r, f)
            if universe != 'all' and u != universe:
                continue
            key = (r['network_mode'], r['dataset'], r['model'], r.get('seed'), u)
            if key in seen:
                raise ValueError(f'Duplicate result for the SAME universe: {key} (file: {f})')
            seen.add(key)
            steps = r.get('steps', [])
            if len(steps) != len(TEST_SOURCES):
                raise ValueError(f'Expected {len(TEST_SOURCES)} test transitions in {f}')
            for t, s in zip(TEST_SOURCES, steps):
                if int(s['source_t']) != t or int(s['target_t']) != t+1:
                    raise ValueError(f'Off-protocol test step: {f}')
                yield dict(network=r['network_mode'], dataset=r['dataset'],
                           universe=u, model=r['model'],
                           seed=r.get('seed') if r.get('seed') is not None else 'baseline',
                           source_t=t, target_t=t+1, target_phase=(t+1)%12,
                           ap=s['AP'], prevalence=s['prevalence'],
                           positives=s['positives'], n_candidates=s['n_candidates'],
                           recall_persistent=s.get('recall_persistent'),
                           recall_reappeared=s.get('recall_reappeared'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', nargs='+',
                    default=['results_cycle_holdout', 'results_reference_holdout',
                             'results_paper_ports'])
    ap.add_argument('--universe', choices=('static_all', 'historical', 'all'),
                    default='static_all',
                    help='Keep candidate universes distinct (default: primary static_all).')
    ap.add_argument('--output', default='results_publication/transition_models.csv')
    a = ap.parse_args()
    values = list(rows(a.results, universe=a.universe))
    if not values:
        raise SystemExit(f'No results found for --universe {a.universe}')
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)
    print(f'Wrote {len(values)} {a.universe} transition-level observations to {out}; '
          'do not treat them as independent biological replicates')


if __name__ == '__main__':
    main()
