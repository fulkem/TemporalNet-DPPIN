#!/usr/bin/env python3
"""Article values that are computed from the prepared datasets rather than from stored run records.

1. Tie-break-free soft seasonal rule (Table 2 row; main-text neural-minus-rule contrasts).
   The stored soft baseline `rule_seasonal_soft` (src/dppin/baselines.py) adds a 1e-6 current-edge-weight
   tie-break. This script scores the same generator-aware soft rule WITHOUT that term, on the same
   static-PPI candidates and cycle-3 test targets, for all three constructions.
2. Table S1 dataset profile (proteins, eligible static pairs, mean causal test prevalence).
3. Ito-Lambert overlap quoted in the transfer text (shared protein names, shared eligible static pairs).
4. Integrity of the prepared datasets:
   * content_sha256: SHA-256 of the decoded arrays (names, dtypes, shapes, little-endian bytes), compared
     with provenance/processed_datasets_content_sha256.txt. Unlike a hash of the NPZ file bytes it does not
     depend on compression; unlike the embedded `source_hash` (a fingerprint of the raw DPPIN files and
     construction settings, recorded by every neural run) it changes when any array changes. On a mismatch
     the per-array digests in provenance/processed_datasets_content_arrays.csv name the arrays that differ.
   * every test target ranks all eligible static pairs (the static_all universe); their number is written
     out so that reproduce_final_tables.py can check the candidate count of every stored record step.
   * the test-target APs of the ten stored baselines, re-scored from the arrays with src/dppin/baselines.py;
     reproduce_final_tables.py requires them to equal the 360 stored baseline records.

It reuses the unmodified src/dppin functions, trains nothing and changes no stored result.

Outputs (in --outdir): untied_soft_rule_by_target.csv, untied_soft_rule_macro.csv, dataset_profile.csv,
ito_lambert_overlap.csv, processed_data_hashes.csv, processed_data_arrays.csv,
baseline_step_AP_from_prepared_data.csv.
Exits with status 1 if an input is missing or changed, or a value differs from the published article.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if (REPO / 'src' / 'dppin').is_dir():
    sys.path.insert(0, str(REPO / 'src'))  # this checkout's code, even if another copy is installed
import dppin  # noqa: E402
from dppin.baselines import BASELINES, scores  # noqa: E402
from dppin.candidates import build  # noqa: E402
from dppin.data import NAMES, load  # noqa: E402
from dppin.evaluation import average_precision  # noqa: E402
from dppin.protocol import PROTOCOL_ID, TEST_SOURCES  # noqa: E402
from dppin.rules import causal_scores, generated_scores, seasonal_forecast  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manuscript_expected_values import ITO_LAMBERT_OVERLAP, TABLE2_AP, TABLES1_PROFILE  # noqa: E402

NETS = ('original', 'causal', 'hybrid')
MANIFEST_DIR = REPO / 'provenance'
CONTENT_MANIFEST, ARRAY_MANIFEST = 'processed_datasets_content_sha256.txt', 'processed_datasets_content_arrays.csv'


def fail(message):
    raise SystemExit('FAILED ' + message)


def untied_soft_scores(dataset, t, candidates):
    """Generator-aware soft seasonal score for target t+1, with no edge-weight tie-break."""
    rule = causal_scores if dataset.network_mode == 'causal' else generated_scores  # as in baselines.py
    return rule(seasonal_forecast(dataset.expression, t), t + 1, candidates.pairs, soft=True)


def array_digests(path):
    """content_sha256 of an NPZ's decoded payload, and (name, dtype, shape, sha256 of the bytes) per array.

    The payload hash covers each array's name, dtype, shape and little-endian C-order bytes, in name order.
    """
    h, arrays = hashlib.sha256(), []
    with np.load(path, allow_pickle=False) as z:
        for key in sorted(z.files):
            a = np.asarray(z[key])
            a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder('<'))
            h.update(f'{key}\0{a.dtype.str}\0{a.shape}\0'.encode())
            h.update(a.tobytes())
            arrays.append(dict(array=key, dtype=a.dtype.str, shape='x'.join(map(str, a.shape)) or 'scalar',
                               sha256=hashlib.sha256(a.tobytes()).hexdigest()))
    return h.hexdigest(), arrays


def content_sha256(path):
    return array_digests(path)[0]


def relative_name(net, name):
    return f'processed_cycle_holdout_{net}/{name}.npz'


def read_content_manifest(directory):
    path = directory / CONTENT_MANIFEST
    if not path.is_file():
        fail(f'missing content manifest {path}')
    entries = {}
    for line in path.read_text(encoding='utf8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        digest, name = line.split(maxsplit=1)
        if name in entries:
            fail(f'{path}: duplicate entry {name}')
        entries[name] = digest
    expected = {relative_name(net, name) for net in NETS for name in NAMES}
    if set(entries) != expected:
        fail(f'{path}: entries differ from the 36 prepared datasets '
             f'(missing {sorted(expected - set(entries))[:3]}, unexpected {sorted(set(entries) - expected)[:3]})')
    return entries


def write_content_manifest(directory, hashes, arrays):
    targets = (directory / CONTENT_MANIFEST, directory / ARRAY_MANIFEST)
    existing = [str(t) for t in targets if t.exists()]
    if existing:
        fail(f'refusing to overwrite {existing}. Never regenerate the manifest to silence a failed check: '
             'find out first why the prepared data differ. If they were deliberately re-created, delete the '
             'old manifest files and record why.')
    directory.mkdir(parents=True, exist_ok=True)
    lines = ['# SHA-256 of the decoded arrays of each prepared dataset (content_sha256 in',
             '# scripts/publication/reproduce_untied_soft.py), independent of NPZ compression.',
             '# Not comparable with processed_datasets.sha256, which hashes archived NPZ file bytes.']
    lines += [f"{h['content_sha256']}  {relative_name(h['construction'], h['dataset'])}" for h in hashes]
    targets[0].write_text('\n'.join(lines) + '\n', encoding='utf8')
    write_csv(targets[1], arrays)


def read_array_manifest(directory):
    path = directory / ARRAY_MANIFEST
    if not path.is_file():
        return {}
    with path.open(newline='', encoding='utf8') as f:
        return {(r['construction'], r['dataset'], r['array']): r for r in csv.DictReader(f)}


def check_content(hashes, manifest, arrays=(), reference=None):
    changed = [h for h in hashes if manifest.get(relative_name(h['construction'], h['dataset'])) != h['content_sha256']]
    if not changed:
        return
    found = {(r['construction'], r['dataset'], r['array']): r for r in arrays}
    reference = reference or {}
    lines = []
    for h in changed:
        net, name = h['construction'], h['dataset']
        names = sorted({k[2] for k in list(found) + list(reference) if k[:2] == (net, name)})
        diffs = []
        for array in names:
            a, b = reference.get((net, name, array)), found.get((net, name, array))
            if a is None or b is None:
                diffs.append(f"{array}: {'not in the reference' if a is None else 'absent from this file'}")
            elif (a['dtype'], a['shape'], a['sha256']) != (b['dtype'], b['shape'], b['sha256']):
                diffs.append(f"{array}: {a['dtype']} {a['shape']} -> {b['dtype']} {b['shape']}"
                             + ('' if (a['dtype'], a['shape']) != (b['dtype'], b['shape']) else ', values differ'))
        lines.append(f"  {relative_name(net, name)}: {'; '.join(diffs) or 'see processed_data_arrays.csv'}")
    fail(f'{len(changed)} prepared datasets differ from the content manifest:\n' + '\n'.join(lines[:12]) +
         '\nDo not regenerate the manifest to make this pass. The other outputs were written; run '
         'reproduce_final_tables.py with --untied-dir set to this --outdir to see whether the stored '
         'baselines are still reproduced from these arrays.')


def name_pairs(d):
    keys = np.asarray(d.static_keys, dtype=np.int64)
    return {tuple(sorted((str(d.names[u]), str(d.names[v])))) for u, v in zip(keys // d.n, keys % d.n)}


def compute(processed_root):
    by_target, macro, profile, overlap, hashes, arrays, baselines = [], {}, {}, [], [], [], []
    for net in NETS:
        per_prior, loaded = [], {}
        for name in NAMES:
            path = processed_root / relative_name(net, name)
            if not path.is_file():
                fail(f'missing prepared dataset {path}')
            d = load(path)
            if d.network_mode != net or d.protocol_id != PROTOCOL_ID or d.static_keys is None:
                fail(f'{path}: network_mode={d.network_mode}, protocol={d.protocol_id}')
            digest, per_array = array_digests(path)
            hashes.append(dict(construction=net, dataset=name, source_hash=d.source_hash,
                               content_sha256=digest, static_pairs=int(len(d.static_keys))))
            arrays += [dict(construction=net, dataset=name, **a) for a in per_array]
            aps, prevalence = [], []
            for t in TEST_SOURCES:
                c = build(d, t, universe='static_all')
                if len(c.labels) != len(d.static_keys):
                    fail(f'{net}/{name}: target {t + 1} ranks {len(c.labels)} candidates, '
                         f'not all {len(d.static_keys)} eligible static pairs')
                ap = float(average_precision(c.labels, untied_soft_scores(d, t, c)))
                if not np.isfinite(ap):
                    fail(f'{net}/{name}: undefined AP at target {t + 1}')
                by_target.append(dict(construction=net, dataset=name, target_t=t + 1, AP=ap))
                aps.append(ap)
                prevalence.append(float(c.labels.mean()))
                for method in BASELINES:
                    baselines.append(dict(construction=net, dataset=name, method=method, target_t=t + 1,
                                          AP=float(average_precision(c.labels, scores(d, t, c, method))),
                                          n_candidates=int(len(c.labels)), positives=int(c.labels.sum())))
            per_prior.append(float(np.mean(aps)))
            if net == 'causal':
                profile[name] = dict(proteins=int(d.n), pairs=int(len(d.static_keys)),
                                     causal_prevalence=float(np.mean(prevalence)))
            if name in ('DPPIN-Ito', 'DPPIN-Lambert'):
                loaded[name] = d
        macro[net] = float(np.mean(per_prior))
        ito, lambert = loaded['DPPIN-Ito'], loaded['DPPIN-Lambert']
        overlap.append(dict(construction=net,
                            shared_proteins=len(set(map(str, ito.names)) & set(map(str, lambert.names))),
                            shared_static_pairs=len(name_pairs(ito) & name_pairs(lambert))))
    return by_target, macro, profile, overlap, hashes, arrays, baselines


def write_csv(path, rows):
    rows = list(rows)
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(macro, profile, overlap):
    expected = TABLE2_AP['rule_seasonal_soft_no_tiebreak']
    for net in NETS:
        if abs(macro[net] - expected[net]) > 5.1e-5:
            fail(f'Table 2 tie-break-free soft rule, {net}: expected {expected[net]}, found {macro[net]:.6f}')
    for name, exp in TABLES1_PROFILE.items():
        got = profile[name]
        if got['proteins'] != exp['proteins'] or got['pairs'] != exp['pairs'] or \
                abs(got['causal_prevalence'] - exp['causal_prevalence']) > 5.1e-4:
            fail(f'Table S1 {name}: expected {exp}, found {got}')
    for row in overlap:
        if (row['shared_proteins'], row['shared_static_pairs']) != \
                (ITO_LAMBERT_OVERLAP['shared_proteins'], ITO_LAMBERT_OVERLAP['shared_static_pairs']):
            fail(f'Ito-Lambert overlap: expected {ITO_LAMBERT_OVERLAP}, found {row}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--processed-root', type=Path, default=Path('data'),
                   help='folder containing processed_cycle_holdout_{original,causal,hybrid}/')
    p.add_argument('--outdir', type=Path, required=True)
    p.add_argument('--manifest-dir', type=Path, default=MANIFEST_DIR,
                   help=f'folder with {CONTENT_MANIFEST} and {ARRAY_MANIFEST} (default: provenance/)')
    p.add_argument('--write-content-manifest', type=Path, metavar='DIR',
                   help='maintainers: write the content manifest of --processed-root into DIR instead of '
                        'checking it (refuses to overwrite existing manifest files)')
    p.add_argument('--no-check', action='store_true', help='skip comparison with the published values')
    a = p.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    print(f'dppin {dppin.__version__} from {Path(dppin.__file__).parent}')
    by_target, macro, profile, overlap, hashes, arrays, baselines = compute(a.processed_root)
    write_csv(a.outdir / 'untied_soft_rule_by_target.csv', by_target)
    write_csv(a.outdir / 'untied_soft_rule_macro.csv', [dict(construction=n, macro_AP=macro[n]) for n in NETS])
    write_csv(a.outdir / 'dataset_profile.csv', [dict(dataset=k, **v) for k, v in profile.items()])
    write_csv(a.outdir / 'ito_lambert_overlap.csv', overlap)
    write_csv(a.outdir / 'processed_data_hashes.csv', hashes)
    write_csv(a.outdir / 'processed_data_arrays.csv', arrays)
    write_csv(a.outdir / 'baseline_step_AP_from_prepared_data.csv', baselines)
    print('Tie-break-free soft rule macro AP:', {n: round(macro[n], 4) for n in NETS})
    if a.write_content_manifest:
        write_content_manifest(a.write_content_manifest, hashes, arrays)
        print(f'Wrote the content manifest of {len(hashes)} prepared datasets to {a.write_content_manifest}')
    else:
        check_content(hashes, read_content_manifest(a.manifest_dir), arrays, read_array_manifest(a.manifest_dir))
        print(f'PASS: the decoded arrays of all {len(hashes)} prepared datasets match {CONTENT_MANIFEST}.')
    if not a.no_check:
        check(macro, profile, overlap)
        print('PASS: Table 2 tie-break-free soft rule (3 constructions), Table S1 (12 priors) and the '
              'Ito-Lambert overlap (366 proteins, 7 pairs) match the article.')


if __name__ == '__main__':
    main()
