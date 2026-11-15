#!/usr/bin/env python3
"""Recompute the article's tables and quoted statistics from the stored run records.

Reads, without training or re-scoring:
  * 1,872 result.json records at fixed paths under --results-root (static-PPI candidate universe):
      864 main neural runs   8 models x 12 PPI priors x 3 constructions x seeds 42/43/44
      648 matched controls   GCN-GRU/GAT-GRU x {no_topology, no_edge_weight, neither} x 12 x 3 x 3
      360 baseline records   10 non-neural methods x 12 x 3 (includes the 72 seasonal-rule records)
  * the per-target tie-break-free soft-rule APs written by reproduce_untied_soft.py (--untied-dir);
  * three exported summaries in results/summary/: transfer_detailed.csv, transfer_summary.csv and
    functional_attribution/go_degree_matched_enrichment.csv.

Writes (in --outdir): Table 2, Table 3, Tables S2-S6, the main-text contrasts and transition-resolved
topology effects as CSV files, plus verification_report.json.

Checks:
  * every record: protocol, split, test steps 23->24 ... 34->35, identity, candidate universe, ablation;
    each step's candidate counts and prevalence; every summary metric equal to the mean of its finite step
    values (dppin.evaluation.aggregate_steps) and AP_lift; no record outside the article run set;
  * candidate sets: run records store counts, not pairs. Every step of every record must rank exactly the
    number of eligible static pairs of its prepared dataset (the whole static_all universe, which is then
    the candidate set itself) and all 52 records of a prior and construction must report the same
    positives at every target;
  * the 360 stored baseline records equal the baselines re-scored from the prepared arrays
    (baseline_step_AP_from_prepared_data.csv from reproduce_untied_soft.py, which also checks the arrays'
    content hashes), and every neural run's dataset hash equals that of the prepared data;
  * the paper-port source hash against src/dppin/paper_ports.py; stored within-group BH q-values;
    transfer in-domain APs against the stored runs; no duplicate or unknown rows in any input CSV;
  * every recomputed value against the published article (manuscript_expected_values.py; tolerance =
    half a unit in the last printed digit).
Exits with status 1 on any failure.

Statistics follow the article: AP is averaged over the 12 test targets within a run (stored summary),
then over seeds within a PPI prior, then over the 12 priors. Bootstrap intervals resample the 12 priors
(10,000 replicates, numpy default_rng(2026), priors in alphabetical order, 2.5/97.5% quantiles).
Global BH uses scipy.stats.false_discovery_control over all GO tests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control

REPO = Path(__file__).resolve().parents[2]
if (REPO / 'src' / 'dppin').is_dir():
    sys.path.insert(0, str(REPO / 'src'))  # this checkout's code, even if another copy is installed
import dppin  # noqa: E402
from dppin.baselines import BASELINES  # noqa: E402
from dppin.data import NAMES  # noqa: E402
from dppin.protocol import PROTOCOL_ID, TEST_SOURCES  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manuscript_expected_values as E  # noqa: E402

NETS = ('original', 'causal', 'hybrid')
DATASETS = tuple(sorted(NAMES))
SEEDS = (42, 43, 44)
TARGETS = tuple(t + 1 for t in TEST_SOURCES)
MASKS = ('no_topology', 'no_edge_weight', 'neither')
CONTROL_MODELS = ('GCNGRU', 'GATGRU')
# Article order (Table 2, Table S3) and the result folder that holds each model's main runs.
NEURAL = {'GCNGRU': 'results_composite_holdout', 'GATGRU': 'results_composite_holdout',
          'SMTGNN': 'results_smtgnn_matched', 'GConvGRU': 'results_reference_holdout',
          'EvolveGCNO': 'results_reference_holdout', 'DySAT': 'results_paper_ports',
          'EvolveGCNH': 'results_reference_holdout', 'VGRNN': 'results_paper_ports'}
CONTROLS_PART, BASELINE_PART = 'results_matched_controls', 'results_cycle_holdout'
PARTS = tuple(sorted(set(NEURAL.values()) | {CONTROLS_PART, BASELINE_PART}))
LABEL = {'GCNGRU': 'GCN-GRU', 'GATGRU': 'GAT-GRU', 'SMTGNN': 'SM-TGNN (adapted)',
         'GConvGRU': 'GConvGRU', 'EvolveGCNO': 'EvolveGCN-O', 'DySAT': 'DySAT (adapted)',
         'EvolveGCNH': 'EvolveGCN-H', 'VGRNN': 'VGRNN (adapted)',
         'GCNGRU|neither': 'GCN-GRU (expression only)', 'GATGRU|neither': 'GAT-GRU (expression only)',
         'rule_seasonal': 'Seasonal rule (hard)',
         'rule_seasonal_soft_no_tiebreak': 'Seasonal rule (soft, no tie-break)',
         'rule_seasonal_soft': 'Seasonal rule (soft)',
         'phase_frequency': 'Phase frequency', 'recency': 'Recency', 'seasonal12': 'Seasonal-12 copy',
         'edge_weight': 'Current edge weight', 'frequency': 'Historical frequency',
         'persistence': 'Persistence', 'edgebank_inf': 'EdgeBank (inf)'}
TABLE2_ROWS = tuple(NEURAL) + ('GCNGRU|neither', 'GATGRU|neither', 'rule_seasonal',
                               'rule_seasonal_soft_no_tiebreak', 'rule_seasonal_soft')
TABLE_S2_ROWS = ('phase_frequency', 'recency', 'seasonal12', 'edge_weight', 'frequency',
                 'persistence', 'edgebank_inf')
S3_METRICS = {'AP': 'mean_AP', 'AUROC': 'mean_AUROC', 'F1': 'mean_F1', 'MCC': 'mean_MCC',
              'R_pers': 'mean_recall_persistent', 'R_reap': 'mean_recall_reappeared',
              'precision': 'mean_precision', 'recall': 'mean_recall'}
# Step metrics that dppin.evaluation.aggregate_steps averages (finite values only) into summary['mean_<key>'].
AGGREGATED = ('AP', 'AUROC', 'random_AP', 'precision', 'recall', 'F1', 'MCC', 'coverage',
              'recall_persistent', 'recall_reappeared')
TOL4, TOL3 = 5.1e-5, 5.1e-4      # half a unit in the 4th / 3rd printed decimal (+ float slack)
EXACT = 1e-11                    # for values that must agree to floating-point precision
SERIAL = 1e-12                   # values re-derived from serialized floats (the stored records agree exactly)


class Failed(SystemExit):
    pass


def fail(message):
    raise Failed('FAILED ' + message)


class Checks:
    def __init__(self):
        self.counts, self.failures = Counter(), []

    def ok(self, group, condition, message):
        self.counts[group] += 1
        if not condition:
            self.failures.append(f'{group}: {message}')

    def close(self, group, label, found, expected, tol):
        good = found is not None and np.isfinite(found) and abs(float(found) - expected) <= tol
        self.ok(group, good, f'{label}: expected {expected}, found {found}')

    def equal(self, group, label, found, expected):
        self.ok(group, found == expected, f'{label}: expected {expected}, found {found}')


# ----------------------------------------------------------------------------- loading

def expected_records(root):
    for net in NETS:
        for ds in DATASETS:
            for model, part in NEURAL.items():
                for seed in SEEDS:
                    yield ('main', net, ds, model, seed, 'full'), \
                        root / part / net / 'static_all' / ds / model / f'seed{seed}' / 'result.json'
            for model in CONTROL_MODELS:
                for mask in MASKS:
                    for seed in SEEDS:
                        yield ('control', net, ds, model, seed, mask), \
                            root / CONTROLS_PART / net / 'static_all' / ds / model / f'ablation_{mask}' / \
                            f'seed{seed}' / 'result.json'
            for method in BASELINES:
                yield ('baseline', net, ds, method, None, 'full'), \
                    root / BASELINE_PART / net / 'static_all' / ds / method / 'baseline' / 'result.json'


def problems_with(key, r):
    kind, net, ds, model, seed, mask = key
    pro, cfg = r.get('protocol') or {}, r.get('config') or {}
    out = []
    if pro.get('id') != PROTOCOL_ID:
        out.append(f"protocol {pro.get('id')}")
    if (pro.get('train_target_t'), pro.get('validation_target_t'), pro.get('test_target_t')) != \
            ([3, 11], [12, 23], [24, 35]):
        out.append('train/validation/test targets differ from the cycle-held-out split')
    if [(s.get('source_t'), s.get('target_t')) for s in r.get('steps', [])] != [(t, t + 1) for t in TEST_SOURCES]:
        out.append('test steps are not 23->24 ... 34->35')
    for field, value in (('network_mode', net), ('dataset', ds), ('model', model), ('seed', seed)):
        if r.get(field) != value:
            out.append(f'{field}={r.get(field)!r}, expected {value!r}')
    universe = r.get('universe') or cfg.get('universe') or pro.get('candidate_rule')
    if universe != 'static_all':
        out.append(f'candidate universe {universe!r}')
    ablation = r.get('input_ablation') or cfg.get('input_ablation') or 'full'
    if ablation != mask:
        out.append(f'input_ablation {ablation!r}, expected {mask!r}')
    if not isinstance(r.get('summary'), dict) or 'mean_AP' not in r['summary']:
        out.append('no summary.mean_AP')
    elif len(r.get('steps', [])) == len(TEST_SOURCES):
        out += consistency_problems(r['steps'], r['summary'])
    return out


def consistency_problems(steps, summary):
    """Each step's counts and prevalence, and each summary value against the mean of its step values."""
    missing = sorted({f for s in steps for f in AGGREGATED + ('n_candidates', 'positives', 'negatives', 'prevalence')
                      if f not in s})
    if missing:
        return [f'steps lack {missing}']
    out = []
    for s in steps:
        n, pos, neg = (finite(s[k]) for k in ('n_candidates', 'positives', 'negatives'))
        if not n > 0 or n != pos + neg:
            out.append(f"target {s['target_t']}: n_candidates {n} != positives {pos} + negatives {neg}")
        elif abs(finite(s['prevalence']) - pos / n) > SERIAL or abs(finite(s['random_AP']) - pos / n) > SERIAL:
            out.append(f"target {s['target_t']}: prevalence or random_AP differs from positives / n_candidates")
    for key in AGGREGATED:
        if f'mean_{key}' not in summary:
            out.append(f'summary lacks mean_{key}')
            continue
        v = np.array([finite(s[key]) for s in steps])
        expected = float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else float('nan')
        found = finite(summary[f'mean_{key}'])
        if np.isnan(expected) != np.isnan(found) or abs(found - expected) > SERIAL:
            out.append(f'summary mean_{key}={found} differs from the mean of its step values ({expected})')
    if 'AP_lift' in summary and np.isfinite(finite(summary.get('mean_random_AP'))) and finite(summary['mean_random_AP']) > 0:
        expected = finite(summary['mean_AP']) / finite(summary['mean_random_AP'])
        if not abs(finite(summary['AP_lift']) - expected) <= SERIAL * max(1.0, abs(expected)):
            out.append(f"summary AP_lift={summary['AP_lift']} differs from mean_AP / mean_random_AP ({expected})")
    return out


def load_runs(root, allow_extra):
    runs, rel, missing = {}, {}, []
    for key, path in expected_records(root):
        relative = path.relative_to(root).as_posix()
        if not path.is_file():
            missing.append(relative)
            continue
        r = json.loads(path.read_text())
        problems = problems_with(key, r)
        if problems:
            fail(f'{relative}: ' + '; '.join(problems))
        runs[key], rel[key] = r, relative
    if missing:
        fail(f'{len(missing)} expected result.json files are missing, e.g. {missing[:3]}')
    expected = set(rel.values())
    present, historical = set(), 0
    for part in PARTS:
        for net in NETS:
            base = root / part / net / 'static_all'
            present.update(p.relative_to(root).as_posix() for p in base.rglob('result.json'))
        if part == BASELINE_PART:
            historical = sum(1 for net in NETS for _ in (root / part / net / 'historical').rglob('result.json'))
    extra = sorted(present - expected)
    if extra and not allow_extra:
        fail(f'{len(extra)} unexpected result.json files in the static-PPI result folders, e.g. {extra[:3]} '
             '(move them away, or pass --allow-extra to ignore them)')
    counts = Counter(k[0] for k in runs)
    return runs, rel, dict(counts, summary_values_checked=len(runs) * len(AGGREGATED),
                           historical_baseline_records_not_used=historical, ignored_extra=len(extra))


def provenance(runs, processed_hashes, checks):
    port_file = Path(dppin.__file__).resolve().parent / 'paper_ports.py'
    port_hash = hashlib.sha256(port_file.read_bytes()).hexdigest()
    ports = [r for k, r in runs.items() if k[0] == 'main' and NEURAL[k[3]] == 'results_paper_ports']
    recorded = Counter((r.get('model_backend') or {}).get('port_source_sha256') for r in ports)
    checks.equal('provenance', f'paper-port runs whose port_source_sha256 equals sha256({port_file.name})',
                 recorded.get(port_hash, 0), 216)
    info = dict(dppin_version=dppin.__version__, dppin_package=str(port_file.parent),
                paper_port_source_sha256=port_hash)
    neural = [(k, r) for k, r in runs.items() if k[0] != 'baseline']
    mismatched = [k for k, r in neural if r.get('source_sha256') != processed_hashes[(k[1], k[2])][0]]
    checks.equal('provenance', 'neural runs whose source_sha256 differs from the prepared dataset hash',
                 len(mismatched), 0)
    return dict(info, neural_runs_with_dataset_hash_checked=len(neural))


# ----------------------------------------------------------------------------- statistics

def finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float('nan')
    return x if np.isfinite(x) else float('nan')


def bootstrap(values, reps=10000, seed=2026):
    a = np.asarray(values, dtype=float)
    if a.shape != (len(DATASETS),) or not np.all(np.isfinite(a)):
        fail(f'bootstrap needs one finite value per PPI prior, got {a}')
    z = a[np.random.default_rng(seed).integers(0, len(a), size=(reps, len(a)))].mean(axis=1)
    return float(a.mean()), float(np.quantile(z, .025)), float(np.quantile(z, .975))


def per_prior(runs, kind, net, model, mask='full', value=lambda r: r['summary']['mean_AP']):
    """One value per PPI prior: mean over seeds (finite values only) of value(run)."""
    out = []
    for ds in DATASETS:
        seeds = (None,) if kind == 'baseline' else SEEDS
        v = np.array([finite(value(runs[(kind, net, ds, model, s, mask)])) for s in seeds])
        out.append(float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else float('nan'))
    return out


def step_value(run, target, field):
    step = run['steps'][TARGETS.index(target)]
    if step['target_t'] != target:
        fail('step order')
    return step[field]


def read_keyed_csv(path, columns, allowed, hint=''):
    """Rows of a CSV keyed by its first len(allowed) columns; rejects unknown and duplicate keys."""
    if not path.is_file():
        fail(f'missing {path}{hint}')
    with path.open(newline='', encoding='utf8') as f:
        reader = csv.DictReader(f)
        absent = [c for c in columns if c not in (reader.fieldnames or [])]
        if absent:
            fail(f'{path}: no column(s) {absent}')
        rows = {}
        for line, r in enumerate(reader, 2):
            key = []
            for col, values in zip(columns, allowed):
                value = r[col]
                if values is not None and isinstance(next(iter(values)), int):
                    try:
                        value = int(value)
                    except (TypeError, ValueError):
                        fail(f'{path}:{line}: {col} {value!r} is not an integer')
                if values is not None and value not in values:
                    fail(f'{path}:{line}: unknown {col} {value!r}')
                key.append(value)
            key = tuple(key)
            if key in rows:
                fail(f'{path}:{line}: duplicate row for {key}')
            rows[key] = r
    return rows


def load_untied(untied_dir):
    path = untied_dir / 'untied_soft_rule_by_target.csv'
    rows = read_keyed_csv(path, ('construction', 'dataset', 'target_t', 'AP'), (NETS, DATASETS, TARGETS),
                          '; run reproduce_untied_soft.py first')
    expected = {(net, ds, t) for net in NETS for ds in DATASETS for t in TARGETS}
    if set(rows) != expected:
        fail(f'{path}: no rows for {sorted(expected - set(rows))[:3]}')
    ap = {k: finite(r['AP']) for k, r in rows.items()}
    if not all(np.isfinite(v) for v in ap.values()):
        fail(f'{path}: AP values must be finite')
    return {net: [float(np.mean([ap[(net, ds, t)] for t in TARGETS])) for ds in DATASETS] for net in NETS}


def load_processed_hashes(untied_dir):
    """{(construction, dataset): (embedded source_hash, number of eligible static pairs)}."""
    path = untied_dir / 'processed_data_hashes.csv'
    rows = read_keyed_csv(path, ('construction', 'dataset', 'source_hash', 'static_pairs'), (NETS, DATASETS),
                          '; run reproduce_untied_soft.py first')
    if len(rows) != len(NETS) * len(DATASETS):
        fail(f'{path}: expected {len(NETS) * len(DATASETS)} prepared datasets, found {len(rows)}')
    return {k: (r['source_hash'], int(r['static_pairs'])) for k, r in rows.items()}


def load_prepared_baselines(untied_dir):
    path = untied_dir / 'baseline_step_AP_from_prepared_data.csv'
    rows = read_keyed_csv(path, ('construction', 'dataset', 'method', 'target_t', 'AP', 'n_candidates', 'positives'),
                          (NETS, DATASETS, BASELINES, TARGETS), '; run reproduce_untied_soft.py first')
    expected = len(NETS) * len(DATASETS) * len(BASELINES) * len(TARGETS)
    if len(rows) != expected:
        fail(f'{path}: expected {expected} rows, found {len(rows)}')
    return {k: (finite(r['AP']), int(r['n_candidates']), int(r['positives'])) for k, r in rows.items()}


def candidate_sets(runs, processed, checks):
    """Records store candidate counts, not pairs. On the static_all universe every step ranks all eligible
    static pairs, so a count equal to the prepared dataset's number of static pairs identifies the set."""
    sets, wrong_size = defaultdict(set), 0
    for key, r in runs.items():
        for s in r['steps']:
            sets[(key[1], key[2], s['target_t'])].add((s['n_candidates'], s['positives']))
            wrong_size += s['n_candidates'] != processed[(key[1], key[2])][1]
    checks.equal('Candidate sets', 'transitions (construction x prior x target)', len(sets),
                 len(NETS) * len(DATASETS) * len(TARGETS))
    checks.equal('Candidate sets', 'record steps not ranking all eligible static pairs of their dataset',
                 wrong_size, 0)
    checks.equal('Candidate sets', 'transitions whose 52 records disagree on candidate count or positives',
                 sum(len(v) != 1 for v in sets.values()), 0)


def prepared_vs_stored(runs, prepared, checks):
    worst, counts = 0.0, 0
    for (net, ds, method, target), (ap, n, pos) in prepared.items():
        step = runs[('baseline', net, ds, method, None, 'full')]['steps'][TARGETS.index(target)]
        worst = max(worst, abs(ap - finite(step['AP'])) if np.isfinite(ap) else float('inf'))
        counts += (n, pos) != (step['n_candidates'], step['positives'])
    checks.close('Prepared data vs stored baselines',
                 f'max |re-scored - stored AP| over {len(prepared)} baseline test steps', worst, 0.0, SERIAL)
    checks.equal('Prepared data vs stored baselines', 'baseline test steps with different candidates', counts, 0)


def write_csv(path, rows):
    rows = list(rows)
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- tables

def table2(runs, untied, checks, out):
    values = {}
    for net in NETS:
        for method in TABLE2_ROWS:
            if method in NEURAL:
                v = per_prior(runs, 'main', net, method)
            elif method.endswith('|neither'):
                v = per_prior(runs, 'control', net, method.split('|')[0], 'neither')
            elif method == 'rule_seasonal_soft_no_tiebreak':
                v = untied[net]
            else:
                v = per_prior(runs, 'baseline', net, method)
            values[(net, method)] = v
    wide, long = [], []
    for method in TABLE2_ROWS:
        row = dict(method=method, label=LABEL[method])
        for net in NETS:
            mean, lo, hi = bootstrap(values[(net, method)])
            row[net] = mean
            long.append(dict(construction=net, method=method, label=LABEL[method], macro_AP=mean,
                             bootstrap_low=lo, bootstrap_high=hi))
            checks.close('Table 2', f'{method}/{net}', mean, E.TABLE2_AP[method][net], TOL4)
        wide.append(row)
    write_csv(out / 'table2_macro_AP.csv', wide)
    write_csv(out / 'table2_macro_AP_bootstrap.csv', long)
    write_csv(out / 'per_prior_AP.csv', [dict(construction=net, method=m, dataset=ds, AP=v)
                                         for (net, m), vals in values.items() for ds, v in zip(DATASETS, vals)])
    # Main-text contrasts: neural model minus the tie-break-free soft rule.
    rows = []
    for net in NETS:
        for model in NEURAL:
            diff = np.subtract(values[(net, model)], untied[net])
            mean, lo, hi = bootstrap(diff)
            rows.append(dict(construction=net, model=model, label=LABEL[model],
                             mean_neural_minus_untied_soft_rule=mean, bootstrap_low=lo, bootstrap_high=hi,
                             priors_neural_higher=int((diff > 0).sum()), priors=len(diff)))
            exp = E.MAIN_TEXT_UNTIED_CONTRASTS.get(f'{net}|{model}')
            if exp:
                for name, found in (('mean', mean), ('low', lo), ('high', hi)):
                    checks.close('Main-text untied-rule contrasts', f'{net}/{model} {name}', found, exp[name], TOL4)
                if 'datasets_neural_higher' in exp:
                    checks.equal('Main-text untied-rule contrasts', f'{net}/{model} priors where neural is higher',
                                 int((diff > 0).sum()), exp['datasets_neural_higher'])
    write_csv(out / 'neural_minus_untied_soft_rule.csv', rows)
    return values


def table3(runs, checks, out):
    rows = []
    for net in NETS:
        for model in CONTROL_MODELS:
            for mask in MASKS:
                diff = [float(np.mean([runs[('main', net, ds, model, s, 'full')]['summary']['mean_AP'] -
                                       runs[('control', net, ds, model, s, mask)]['summary']['mean_AP']
                                       for s in SEEDS])) for ds in DATASETS]
                mean, lo, hi = bootstrap(diff)
                rows.append(dict(construction=net, model=model, removed=mask, mean_full_minus_masked_AP=mean,
                                 bootstrap_low=lo, bootstrap_high=hi, priors_favoring_full=sum(x > 0 for x in diff)))
                checks.close('Table 3', f'{net}/{model}/{mask}', mean, E.TABLE3_ABLATION[f'{net}|{model}|{mask}'], TOL4)
                if mask == 'no_topology':
                    exp_lo, exp_hi = E.MAIN_TEXT_TOPOLOGY_INTERVALS[f'{net}|{model}']
                    checks.close('Table 3', f'{net}/{model}/no_topology interval low', lo, exp_lo, TOL4)
                    checks.close('Table 3', f'{net}/{model}/no_topology interval high', hi, exp_hi, TOL4)
    write_csv(out / 'table3_information_ablation.csv', rows)


def table_s2(runs, checks, out):
    rows = []
    for method in TABLE_S2_ROWS:
        row = dict(method=method, label=LABEL[method])
        for net in NETS:
            row[net] = float(np.mean(per_prior(runs, 'baseline', net, method)))
            checks.close('Table S2', f'{method}/{net}', row[net], E.TABLES2_BASELINES[method][net], TOL4)
        rows.append(row)
    write_csv(out / 'tableS2_other_baselines.csv', rows)


def table_s3(runs, checks, out):
    rows = []
    for net in NETS:
        for method in tuple(NEURAL) + ('rule_seasonal', 'rule_seasonal_soft'):
            kind = 'main' if method in NEURAL else 'baseline'
            row = dict(construction=net, method=method, label=LABEL[method])
            for col, key in S3_METRICS.items():
                v = np.array(per_prior(runs, kind, net, method, value=lambda r, k=key: r['summary'].get(k)))
                row[col] = float(v[np.isfinite(v)].mean())
                if col in ('R_pers', 'R_reap'):
                    row[f'priors_with_{col}'] = int(np.isfinite(v).sum())
                else:
                    checks.equal('Table S3', f'{net}/{method} {col} defined for every prior', int(np.isfinite(v).sum()), 12)
                exp = E.TABLES3_SECONDARY[f'{net}|{method}'].get(col)
                if exp is not None:
                    checks.close('Table S3', f'{net}/{method} {col}', row[col], exp, TOL3)
            rows.append(row)
    write_csv(out / 'tableS3_secondary_metrics.csv', rows)


def table_s4(runs, rel, detailed_csv, summary_csv, checks, out):
    directions = ('Ito_to_Lambert', 'Lambert_to_Ito')
    detail = list(read_keyed_csv(detailed_csv, ('construction', 'direction', 'model', 'seed', 'source', 'target',
                                                'transfer_AP', 'in_domain_AP', 'AP_difference', 'reference_result'),
                                 (NETS, directions, tuple(NEURAL), SEEDS)).values())
    summary = read_keyed_csv(summary_csv, ('construction', 'direction', 'model', 'transfer_AP', 'in_domain_AP',
                                           'AP_difference'), (NETS, directions, tuple(NEURAL)))
    groups = defaultdict(list)
    for r in detail:
        net, direction, model, seed = r['construction'], r['direction'], r['model'], int(r['seed'])
        src, tgt = (f'DPPIN-{x}' for x in direction.split('_to_'))
        checks.equal('Table S4 inputs', f'{net}/{direction}/{model}/{seed} source and target priors',
                     (r['source'], r['target']), (src, tgt))
        key = ('main', net, tgt, model, seed, 'full')
        if key not in runs:
            fail(f'{detailed_csv}: no stored in-domain run for {key}')
        checks.equal('Table S4 inputs', f'{net}/{direction}/{model}/{seed} in-domain record path',
                     r['reference_result'], rel[key])
        checks.close('Table S4 inputs', f'{net}/{direction}/{model}/{seed} in-domain AP equals stored run',
                     float(r['in_domain_AP']), runs[key]['summary']['mean_AP'], EXACT)
        checks.close('Table S4 inputs', f'{net}/{direction}/{model}/{seed} AP difference',
                     float(r['AP_difference']), float(r['transfer_AP']) - float(r['in_domain_AP']), EXACT)
        groups[(net, direction, model)].append(r)
    checks.equal('Table S4 inputs', 'transfer evaluations', len(detail), E.TRANSFER_STATISTICS['evaluations'])
    checks.equal('Table S4 inputs', 'groups (construction x direction x model)', len(groups), E.TRANSFER_STATISTICS['groups'])
    checks.equal('Table S4 inputs', 'summary groups equal detailed groups', set(summary), set(groups))
    rows = []
    for key in sorted(groups):
        g = groups[key]
        checks.equal('Table S4 inputs', f'{key} seeds', sorted(int(r['seed']) for r in g), list(SEEDS))
        transfer = np.mean([float(r['transfer_AP']) for r in g])
        in_domain = [float(r['in_domain_AP']) for r in g]
        gap = float(np.mean([float(r['AP_difference']) for r in g]))
        sd = float(np.std(in_domain, ddof=1))
        row = dict(construction=key[0], direction=key[1], model=key[2], transfer_AP=float(transfer),
                   in_domain_AP=float(np.mean(in_domain)), AP_difference=gap, target_trained_seed_sd=sd,
                   exceeds_twice_own_sd=abs(gap) > 2 * sd)
        s = summary.get(key, {})
        for col in ('transfer_AP', 'in_domain_AP', 'AP_difference'):
            checks.close('Table S4 inputs', f'{key} {col} equals transfer_summary.csv', row[col], finite(s.get(col)), EXACT)
            checks.close('Table S4', f'{key} {col}', row[col], E.TABLES4_TRANSFER['|'.join(key)][col], TOL4)
        rows.append(row)
    write_csv(out / 'tableS4_transfer.csv', rows)
    gaps = np.array([r['AP_difference'] for r in rows])
    stats = dict(evaluations=len(detail), groups=len(rows), negative_groups=int((gaps < 0).sum()),
                 median_gap=float(np.median(gaps)), min_gap=float(gaps.min()), max_gap=float(gaps.max()),
                 median_target_trained_seed_sd=float(np.median([r['target_trained_seed_sd'] for r in rows])),
                 groups_exceeding_twice_own_sd=int(sum(r['exceeds_twice_own_sd'] for r in rows)))
    for name, exp in E.TRANSFER_STATISTICS.items():
        if isinstance(exp, int):
            checks.equal('Transfer statistics', name, stats[name], exp)
        else:
            checks.close('Transfer statistics', name, stats[name], exp, TOL4)
    (out / 'transfer_statistics.json').write_text(json.dumps(stats, indent=2) + '\n')


def table_s5_and_transitions(runs, checks, out):
    net, rows = 'causal', []
    for target in TARGETS:
        hard = [step_value(runs[('baseline', net, ds, 'rule_seasonal', None, 'full')], target, 'AP') for ds in DATASETS]
        prevalence = [step_value(runs[('baseline', net, ds, 'rule_seasonal', None, 'full')], target, 'prevalence')
                      for ds in DATASETS]
        neural = {m: per_prior(runs, 'main', net, m, value=lambda r, t=target: step_value(r, t, 'AP'))
                  for m in CONTROL_MODELS}
        for m in CONTROL_MODELS:   # every method is scored on the same candidates
            p = per_prior(runs, 'main', net, m, value=lambda r, t=target: step_value(r, t, 'prevalence'))
            checks.close('Table S5', f'target {target} {m} prevalence equals rule prevalence',
                         float(np.max(np.abs(np.subtract(p, prevalence)))), 0.0, EXACT)
        row = dict(target_t=target, hard=float(np.mean(hard)), GCNGRU=float(np.mean(neural['GCNGRU'])),
                   GATGRU=float(np.mean(neural['GATGRU'])))
        row.update(hard_minus_GCNGRU=row['hard'] - row['GCNGRU'], hard_minus_GATGRU=row['hard'] - row['GATGRU'],
                   prevalence=float(np.mean(prevalence)))
        for col, exp in E.TABLES5_CAUSAL_TARGETS[target].items():
            checks.close('Table S5', f'target {target} {col}', row[col], exp, TOL4)
        rows.append(row)
    write_csv(out / 'tableS5_causal_targets.csv', rows)
    # Transition-resolved topology effect (Supplementary Fig. S1; values quoted in the main text).
    rows = []
    for model in CONTROL_MODELS:
        for target in TARGETS:
            diff = [float(np.mean([step_value(runs[('main', net, ds, model, s, 'full')], target, 'AP') -
                                   step_value(runs[('control', net, ds, model, s, 'no_topology')], target, 'AP')
                                   for s in SEEDS])) for ds in DATASETS]
            mean, lo, hi = bootstrap(diff)
            rows.append(dict(construction=net, model=model, target_t=target, mean_full_minus_no_topology_AP=mean,
                             bootstrap_low=lo, bootstrap_high=hi))
            for name, found in (('mean', mean), ('low', lo), ('high', hi)):
                exp = E.MAIN_TEXT_TRANSITION_TOPOLOGY.get(f'{model}|{target}', {}).get(name)
                if exp is not None:
                    checks.close('Main-text transition topology', f'{model} target {target} {name}', found, exp, TOL4)
    write_csv(out / 'causal_topology_effect_by_target.csv', rows)


def bh_within(p):
    """Benjamini-Hochberg step-up q-values (equal to scipy's 'bh'; written out for transparency)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind='stable')
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1].clip(0, 1)
    out = np.empty(len(p))
    out[order] = q
    return out


def table_s6(go_csv, checks, out):
    rows = list(read_keyed_csv(go_csv, ('network', 'dataset', 'model', 'target_t', 'go_id', 'permutation_p',
                                        'BH_q_within_dataset_model', 'effect_vs_background', 'permutations'),
                               (None, None, None, None, None)).values())
    p = np.array([float(r['permutation_p']) for r in rows])
    if not np.all(np.isfinite(p)) or np.any((p <= 0) | (p > 1)):
        fail(f'{go_csv}: invalid permutation p-values')
    stored_within = np.array([float(r['BH_q_within_dataset_model']) for r in rows])
    family = defaultdict(list)
    for i, r in enumerate(rows):
        family[(r['network'], r['dataset'], r['model'], r['target_t'])].append(i)
    recomputed = np.empty(len(rows))
    for idx in family.values():
        recomputed[idx] = bh_within(p[idx])
    checks.close('GO multiplicity', 'max |stored - recomputed within-group BH q|',
                 float(np.max(np.abs(recomputed - stored_within))), 0.0, 1e-12)
    q_global = false_discovery_control(p, method='bh')
    positive = np.array([float(r['effect_vs_background']) > 0 for r in rows])
    within, global_ = positive & (stored_within < .05), positive & (q_global < .05)
    totals = dict(tests=len(rows), positive_within_group_q05=int(within.sum()),
                  positive_global_q05=int(global_.sum()), positive_both=int((within & global_).sum()),
                  permutations=sorted({int(r['permutations']) for r in rows}),
                  families=len(family), networks=sorted({r['network'] for r in rows}),
                  target_t=sorted({int(r['target_t']) for r in rows}))
    per_term = defaultdict(lambda: dict(tested=0, within_q05=0, global_q05=0, priors_within=set()))
    for i, r in enumerate(rows):
        t = per_term[r['go_id']]
        t['tested'] += 1
        t['within_q05'] += int(within[i])
        t['global_q05'] += int(global_[i])
        if within[i]:
            t['priors_within'].add(r['dataset'])
    totals['terms_with_six_within_group'] = sum(1 for go in E.TABLES6_GO_TERMS if per_term[go]['within_q05'] == 6)
    for name in ('tests', 'positive_within_group_q05', 'positive_global_q05', 'positive_both',
                 'terms_with_six_within_group'):
        checks.equal('GO multiplicity', name, totals[name], E.GO_TOTALS[name])
    checks.equal('GO multiplicity', 'permutations per test', totals['permutations'], [E.GO_TOTALS['permutations']])
    table = []
    for go, exp in E.TABLES6_GO_TERMS.items():
        t = per_term[go]
        for col in ('tested', 'within_q05', 'global_q05'):
            checks.equal('Table S6', f'{go} {col}', t[col], exp[col])
        table.append(dict(go_id=go, description=exp['description'], tested=t['tested'],
                          within_q05=t['within_q05'], global_q05=t['global_q05'],
                          priors_with_within_q05=';'.join(sorted(x.replace('DPPIN-', '') for x in t['priors_within']))))
    write_csv(out / 'tableS6_go_terms.csv', table)
    with (out / 'go_tests_with_global_BH.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ['BH_q_global'])
        w.writeheader()
        w.writerows(dict(r, BH_q_global=float(q)) for r, q in zip(rows, q_global))
    six = [go for go in E.TABLES6_GO_TERMS if per_term[go]['within_q05'] == 6]
    for go in six:  # main text: "... in six dataset-model comparisons spanning four PPI priors"
        checks.equal('GO multiplicity', f'{go} PPI priors with within-group q<.05',
                     len(per_term[go]['priors_within']), E.GO_TOTALS['priors_spanned_by_each_term_with_six'])
    totals['priors_spanned_by_terms_with_six'] = sorted({x for go in six for x in per_term[go]['priors_within']})
    (out / 'go_multiplicity_totals.json').write_text(json.dumps(totals, indent=2) + '\n')


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results-root', type=Path, required=True,
                   help='folder containing ' + ', '.join(PARTS))
    p.add_argument('--untied-dir', type=Path, required=True, help='--outdir of reproduce_untied_soft.py')
    p.add_argument('--summary-dir', type=Path, default=REPO / 'results' / 'summary',
                   help='folder with transfer_*.csv and functional_attribution/ (default: results/summary)')
    p.add_argument('--outdir', type=Path, required=True)
    p.add_argument('--allow-extra', action='store_true',
                   help='ignore result.json files that are not part of the article run set')
    a = p.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    checks = Checks()
    runs, rel, counts = load_runs(a.results_root, a.allow_extra)
    checks.equal('Run records', 'records', {k: counts.get(k) for k in ('main', 'control', 'baseline')},
                 dict(main=864, control=648, baseline=360))
    processed = load_processed_hashes(a.untied_dir)
    candidate_sets(runs, processed, checks)
    prov = provenance(runs, processed, checks)
    prepared_vs_stored(runs, load_prepared_baselines(a.untied_dir), checks)
    untied = load_untied(a.untied_dir)
    table2(runs, untied, checks, a.outdir)
    table3(runs, checks, a.outdir)
    table_s2(runs, checks, a.outdir)
    table_s3(runs, checks, a.outdir)
    table_s4(runs, rel, a.summary_dir / 'transfer_detailed.csv', a.summary_dir / 'transfer_summary.csv',
             checks, a.outdir)
    table_s5_and_transitions(runs, checks, a.outdir)
    table_s6(a.summary_dir / 'functional_attribution' / 'go_degree_matched_enrichment.csv', checks, a.outdir)
    report = dict(protocol=PROTOCOL_ID, record_counts=counts, provenance=prov,
                  checks=dict(checks.counts), failures=checks.failures, passed=not checks.failures)
    (a.outdir / 'verification_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Records:', counts)
    for group, n in checks.counts.items():
        bad = sum(1 for f in checks.failures if f.startswith(group + ':'))
        print(f'  {"FAIL" if bad else "ok  "} {group}: {n - bad}/{n} checks')
    if checks.failures:
        print('\n'.join(['', f'FAILED {len(checks.failures)} checks:'] + checks.failures[:50]))
        raise SystemExit(1)
    print(f'PASS: {sum(checks.counts.values())} checks; tables written to {a.outdir}')


if __name__ == '__main__':
    main()
