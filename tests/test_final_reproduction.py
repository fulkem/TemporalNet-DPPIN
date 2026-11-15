"""Synthetic tests for the article reproduction scripts (no stored results or prepared data needed)."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import false_discovery_control

from dppin.baselines import scores
from dppin.candidates import build
from dppin.data import load
from dppin.evaluation import aggregate_steps
from dppin.protocol import PROTOCOL_ID, TEST_SOURCES
from dppin.synthetic import generate
from scripts.publication import manuscript_expected_values as E
from scripts.publication import reproduce_final_tables as T
from scripts.publication import reproduce_untied_soft as U
from scripts.publication.functional_error_attribution import bh as attribution_bh

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- provenance anchors

def test_paper_port_code_is_the_code_that_produced_the_stored_runs():
    # All 216 DySAT/VGRNN runs record this port_source_sha256; editing paper_ports.py breaks provenance.
    digest = hashlib.sha256((REPO / 'src/dppin/paper_ports.py').read_bytes()).hexdigest()
    assert digest == '99d40bb4ff3e6eb3735cd21c7350b8ebbc97edaff27716e7f9f08ed9b06b1657'


def test_figure_package_matches_its_manifest():
    root = REPO / 'figure_generation'
    files = json.loads((root / 'SHA256_MANIFEST.json').read_text())['files']
    assert len(files) == 13
    for name, entry in files.items():
        data = (root / name).read_bytes()
        assert (len(data), hashlib.sha256(data).hexdigest()) == (entry['bytes'], entry['sha256'])


def test_runner_refuses_a_nonempty_output_folder(tmp_path):
    out = tmp_path / 'existing'
    out.mkdir()
    (out / 'old.csv').write_text('stale')
    proc = subprocess.run(['bash', str(REPO / 'scripts/reproduce_final_release.sh'), str(REPO), str(REPO), str(out)],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2 and 'not empty' in proc.stderr
    assert [p.name for p in out.iterdir()] == ['old.csv']


# ----------------------------------------------------------------------------- prepared data

@pytest.mark.parametrize('mode', ['synthetic', 'causal'])
def test_untied_rule_is_the_stored_soft_rule_without_its_tiebreak(tmp_path, mode):
    d = load(generate(tmp_path / 'toy.npz'))
    d.network_mode = mode  # 'causal' switches both implementations to the causal generator
    for t in TEST_SOURCES:
        c = build(d, t, universe='static_all')
        stored = scores(d, t, c, 'rule_seasonal_soft')
        untied = U.untied_soft_scores(d, t, c)
        assert np.array_equal(stored, untied + 1e-6 * c.weights)
        assert np.any(c.weights > 0)  # the tie-break is not vacuous on this toy graph


def test_content_hash_ignores_serialization_but_not_payload_changes(tmp_path):
    path = generate(tmp_path / 'toy.npz')
    reference = U.content_sha256(path)
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    other = tmp_path / 'resaved.npz'
    np.savez(other, **dict(reversed(list(arrays.items()))))  # uncompressed, different member order
    assert other.read_bytes() != path.read_bytes() and U.content_sha256(other) == reference
    arrays['expression'] = arrays['expression'].copy()
    arrays['expression'][0, 0] += 1e-3
    np.savez_compressed(other, **arrays)
    assert U.content_sha256(other) != reference
    assert load(other).source_hash == load(path).source_hash  # the embedded raw-source fingerprint cannot see it


def test_content_manifest_check_names_the_changed_array_and_cannot_be_overwritten(tmp_path):
    hashes = [dict(construction=n, dataset=d, content_sha256=f'{i:064x}')
              for i, (n, d) in enumerate((n, d) for n in U.NETS for d in U.NAMES)]
    arrays = [dict(construction=h['construction'], dataset=h['dataset'], array='expression', dtype='<f4',
                   shape='36x5', sha256='0' * 64) for h in hashes]
    U.write_content_manifest(tmp_path, hashes, arrays)
    U.check_content(hashes, U.read_content_manifest(tmp_path), arrays, U.read_array_manifest(tmp_path))
    changed, changed_arrays = [dict(h) for h in hashes], [dict(a) for a in arrays]
    changed[5]['content_sha256'], changed_arrays[5]['dtype'] = 'f' * 64, '<f8'
    with pytest.raises(SystemExit, match=r'(?s)1 prepared datasets differ.*expression: <f4 36x5 -> <f8 36x5'):
        U.check_content(changed, U.read_content_manifest(tmp_path), changed_arrays, U.read_array_manifest(tmp_path))
    with pytest.raises(SystemExit, match='refusing to overwrite'):
        U.write_content_manifest(tmp_path, hashes, arrays)
    path = tmp_path / U.CONTENT_MANIFEST
    path.write_text('\n'.join(path.read_text().splitlines()[:-1]) + '\n')
    with pytest.raises(SystemExit, match='entries differ'):
        U.read_content_manifest(tmp_path)


def test_shipped_content_manifests_cover_the_36_prepared_datasets():
    files = U.read_content_manifest(U.MANIFEST_DIR)
    arrays = U.read_array_manifest(U.MANIFEST_DIR)
    assert len(files) == 36
    assert {U.relative_name(n, d) for n, d, _ in arrays} == set(files)
    for name in files:
        net = name.split('/')[0].removeprefix('processed_cycle_holdout_')
        expected = {'expression', 'ids', 'names', 'network_mode', 'protocol_id', 'records', 'source_hash',
                    'static_keys'} | ({'input_records'} if net == 'hybrid' else set())
        assert {a for n, d, a in arrays if U.relative_name(n, d) == name} == expected


def test_untied_value_outside_the_published_rounding_fails():
    wrong = dict(E.TABLE2_AP['rule_seasonal_soft_no_tiebreak'])
    wrong['causal'] += 0.0002
    with pytest.raises(SystemExit, match='Table 2 tie-break-free soft rule'):
        U.check(wrong, {}, [])


# ----------------------------------------------------------------------------- statistics

def test_bootstrap_resamples_twelve_priors_with_the_documented_generator():
    values = np.linspace(-0.02, 0.03, 12)
    draws = values[np.random.default_rng(2026).integers(0, 12, size=(10000, 12))].mean(axis=1)
    assert T.bootstrap(values) == (values.mean(), np.quantile(draws, .025), np.quantile(draws, .975))
    with pytest.raises(T.Failed):
        T.bootstrap(values[:11])
    with pytest.raises(T.Failed):
        T.bootstrap(np.r_[values[:11], np.nan])


def test_bh_matches_scipy_and_the_stored_within_group_correction():
    rng = np.random.default_rng(7)
    p = np.round(rng.uniform(0.0005, 1, 400), 3)  # rounded: many ties, as with permutation p-values
    assert np.allclose(T.bh_within(p), false_discovery_control(p, method='bh'), rtol=0, atol=1e-15)
    assert np.allclose(T.bh_within(p), attribution_bh(p), rtol=0, atol=1e-15)


def test_global_bh_spans_all_families_and_counts_positive_effects_only(tmp_path, monkeypatch):
    p = [.001, .02, .4, .9, .008, .07, .5, .7]
    effect = [1, 1, 1, 1, -1, 1, 1, 1]
    terms = ['GO:A', 'GO:B', 'GO:C', 'GO:D'] * 2
    families = [('DPPIN-Ito', 'GCNGRU')] * 4 + [('DPPIN-Lambert', 'GATGRU')] * 4
    within = np.r_[false_discovery_control(p[:4], method='bh'), false_discovery_control(p[4:], method='bh')]
    glob = false_discovery_control(p, method='bh')
    positive = np.array(effect) > 0
    w, g = (within < .05) & positive, (glob < .05) & positive
    expected_terms = {go: dict(description=go, tested=terms.count(go),
                               within_q05=int(sum(w[i] for i, x in enumerate(terms) if x == go)),
                               global_q05=int(sum(g[i] for i, x in enumerate(terms) if x == go)))
                      for go in sorted(set(terms))}
    monkeypatch.setattr(T.E, 'TABLES6_GO_TERMS', expected_terms)
    monkeypatch.setattr(T.E, 'GO_TOTALS', dict(tests=8, positive_within_group_q05=int(w.sum()),
                                               positive_global_q05=int(g.sum()), positive_both=int((w & g).sum()),
                                               permutations=1999, terms_with_six_within_group=0,
                                               priors_spanned_by_each_term_with_six=0))
    path = tmp_path / 'go.csv'
    columns = ['network', 'dataset', 'model', 'target_t', 'go_id', 'permutation_p', 'BH_q_within_dataset_model',
               'effect_vs_background', 'permutations']
    rows = [dict(network='causal', dataset=ds, model=m, target_t=32, go_id=terms[i], permutation_p=p[i],
                 BH_q_within_dataset_model=within[i], effect_vs_background=effect[i], permutations=1999)
            for i, (ds, m) in enumerate(families)]
    write_rows(path, columns, rows)
    checks = T.Checks()
    T.table_s6(path, checks, tmp_path)
    assert not checks.failures
    with (tmp_path / 'go_tests_with_global_BH.csv').open(newline='') as f:
        assert np.allclose([float(r['BH_q_global']) for r in csv.DictReader(f)], glob, rtol=0, atol=1e-15)
    write_rows(path, columns, rows + rows[:1])
    with pytest.raises(T.Failed, match='duplicate row'):
        T.table_s6(path, T.Checks(), tmp_path)


# ----------------------------------------------------------------------------- input CSVs

def write_rows(path, columns, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def untied_rows():
    return [dict(construction=n, dataset=d, target_t=t, AP=0.1) for n in T.NETS for d in T.DATASETS for t in T.TARGETS]


@pytest.mark.parametrize('change, message', [
    (lambda rows: rows + [dict(rows[0], AP=0.3)], 'duplicate row'),
    (lambda rows: rows + [dict(rows[0], dataset='DPPIN-Other')], 'unknown dataset'),
    (lambda rows: rows + [dict(rows[0], target_t=36)], 'unknown target_t'),
    (lambda rows: rows[1:], 'no rows for'),
    (lambda rows: [dict(rows[0], AP='nan')] + rows[1:], 'finite'),
])
def test_untied_input_is_rejected_unless_it_has_one_row_per_target(tmp_path, change, message):
    columns = ['construction', 'dataset', 'target_t', 'AP']
    write_rows(tmp_path / 'untied_soft_rule_by_target.csv', columns, untied_rows())
    assert len(T.load_untied(tmp_path)['causal']) == 12
    write_rows(tmp_path / 'untied_soft_rule_by_target.csv', columns, change(untied_rows()))
    with pytest.raises(T.Failed, match=message):
        T.load_untied(tmp_path)


def test_missing_prepared_data_outputs_are_fatal(tmp_path):
    for loader in (T.load_untied, T.load_processed_hashes, T.load_prepared_baselines):
        with pytest.raises(T.Failed, match='missing'):
            loader(tmp_path)


# ----------------------------------------------------------------------------- stored records

def valid_record(key):
    kind, net, ds, model, seed, mask = key
    steps = [dict(source_t=t, target_t=t + 1, n_candidates=100, positives=5, negatives=95, prevalence=0.05,
                  random_AP=0.05, AP=0.1 + 0.01 * i, AUROC=0.7, precision=0.2, recall=0.3, F1=0.24, MCC=0.2,
                  coverage=1.0, recall_persistent=0.5, recall_reappeared=float('nan') if i % 2 else 0.25)
             for i, t in enumerate(TEST_SOURCES)]
    r = dict(protocol=dict(id=PROTOCOL_ID, train_target_t=[3, 11], validation_target_t=[12, 23],
                           test_target_t=[24, 35]),
             network_mode=net, dataset=ds, model=model, seed=seed, universe='static_all',
             steps=steps, summary=aggregate_steps(steps))
    if mask != 'full':
        r['input_ablation'] = mask
    return r


def test_record_validation_rejects_mismatched_runs():
    key = ('control', 'causal', 'DPPIN-Ito', 'GCNGRU', 43, 'no_topology')
    assert T.problems_with(key, valid_record(key)) == []
    for change in (lambda r: r['protocol'].update(id='five_target_v0'),
                   lambda r: r['protocol'].update(test_target_t=[31, 35]),
                   lambda r: r.update(seed=42),
                   lambda r: r.update(network_mode='hybrid'),
                   lambda r: r.update(universe='historical'),
                   lambda r: r.update(input_ablation='neither'),
                   lambda r: r['steps'].pop(),
                   lambda r: r.pop('summary')):
        r = valid_record(key)
        change(r)
        assert T.problems_with(key, r)


@pytest.mark.parametrize('change, message', [
    (lambda r: r['steps'][0].update(AP=0.9), 'summary mean_AP'),
    (lambda r: r['summary'].update(mean_MCC=0.21), 'summary mean_MCC'),
    (lambda r: r['steps'][3].update(recall_reappeared=0.9), 'summary mean_recall_reappeared'),
    (lambda r: r['summary'].update(AP_lift=1.0), 'AP_lift'),
    (lambda r: r['steps'][2].update(positives=6), 'n_candidates'),
    (lambda r: r['steps'][2].update(prevalence=0.06), 'prevalence'),
    (lambda r: r['steps'][4].pop('F1'), 'steps lack'),
    (lambda r: r['summary'].pop('mean_AUROC'), 'summary lacks mean_AUROC'),
])
def test_record_validation_requires_summaries_consistent_with_their_steps(change, message):
    key = ('main', 'causal', 'DPPIN-Ito', 'VGRNN', 42, 'full')
    record = valid_record(key)
    assert T.problems_with(key, json.loads(json.dumps(record))) == []  # survives a JSON round trip
    change(record)
    assert any(message in problem for problem in T.problems_with(key, record))


def write_tree(root):
    for key, path in T.expected_records(root):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(valid_record(key)))


def test_loader_requires_exactly_the_article_run_set(tmp_path):
    write_tree(tmp_path)
    runs, rel, counts = T.load_runs(tmp_path, allow_extra=False)
    assert (counts['main'], counts['control'], counts['baseline']) == (864, 648, 360)
    processed = {(n, d): ('hash', 100) for n in T.NETS for d in T.DATASETS}
    checks = T.Checks()
    T.candidate_sets(runs, processed, checks)
    assert not checks.failures
    runs[('baseline', 'hybrid', 'DPPIN-Yu', 'recency', None, 'full')]['steps'][7]['n_candidates'] = 101
    T.candidate_sets(runs, processed, checks)
    assert len(checks.failures) == 2
    assert 'not ranking all eligible static pairs' in checks.failures[0] and 'disagree' in checks.failures[1]
    extra = tmp_path / 'results_composite_holdout/causal/static_all/DPPIN-Ito/GCNGRU/seed42_rerun/result.json'
    extra.parent.mkdir(parents=True)
    extra.write_text('{}')
    with pytest.raises(T.Failed, match='unexpected'):
        T.load_runs(tmp_path, allow_extra=False)
    assert T.load_runs(tmp_path, allow_extra=True)[2]['ignored_extra'] == 1
    path = next(p for k, p in T.expected_records(tmp_path) if k[0] == 'baseline')
    path.unlink()
    with pytest.raises(T.Failed, match='missing'):
        T.load_runs(tmp_path, allow_extra=True)


def test_expected_values_cover_every_published_table_cell():
    assert len(E.TABLE2_AP) == 13 and all(len(v) == 3 for v in E.TABLE2_AP.values())
    assert set(E.TABLE2_AP) == set(T.TABLE2_ROWS)
    assert len(E.TABLE3_ABLATION) == 18 and len(E.TABLES1_PROFILE) == 12
    assert set(E.TABLES2_BASELINES) == set(T.TABLE_S2_ROWS)
    assert len(E.TABLES3_SECONDARY) == 30
    assert all(set(v) == {'AP', 'AUROC', 'F1', 'MCC', 'R_pers', 'R_reap'} for v in E.TABLES3_SECONDARY.values())
    assert len(E.TABLES4_TRANSFER) == 48 and sorted(E.TABLES5_CAUSAL_TARGETS) == list(T.TARGETS)
    assert len(E.TABLES6_GO_TERMS) == 4
