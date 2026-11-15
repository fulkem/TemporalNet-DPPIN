#!/usr/bin/env python3
"""Plan or submit one <=50-element, <=8-concurrent Slurm array.

NOTE: The CLI defaults retain a historical sweep for backward compatibility.
For final manuscript workflows always supply the explicit manifest, backend,
processed-data root and result root documented in README.md (Section 5).

No guessed GPU type, partition, QoS or account. CPU mode requests no GPU.
"""
import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# This repository uses the src/ package layout.  Prefer this checkout over
# an older, editable dppin package installed in an otherwise compatible venv.
sys.path.insert(0, str(ROOT / 'src'))


def create_command(manifest, group_size=23, concurrency=8, gpu='any',
                   partition=None, time='04:00:00', device='cuda',
                   universe='static_all', account=None, qos=None, pilot=False,
                   processed_root="data/processed_cycle_holdout", results_root="results_cycle_holdout", after=None,
                   backend='independent'):
    manifest = Path(manifest).resolve()
    with manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('Empty manifest')
    if any(int(row['task_id']) != i for i, row in enumerate(rows)):
        raise ValueError('Manifest IDs must be zero-based and contiguous')
    if group_size < 1 or not 1 <= concurrency <= 8:
        raise ValueError('Group size must be >=1; concurrency must be 1..8')
    if device not in ('cuda', 'cpu'):
        raise ValueError('Device must be cuda or cpu')
    if backend not in ('independent','author','paper_port'):
        raise ValueError('Invalid backend')
    for r in rows:
        if r.get('input_ablation','full') not in ('full','no_topology','no_edge_weight','neither'):
            raise ValueError(f'Invalid input_ablation row: {r}')
    if any(r.get('input_ablation','full') != 'full' for r in rows) and backend != 'independent':
        raise ValueError('Training-matched ablations require backend=independent')
    if backend == 'author':
        from dppin.reference_backends import SUPPORTED
        bad={row['model'] for row in rows} - SUPPORTED
        if bad:
            raise ValueError(f'Author backend not implemented for {sorted(bad)}; '
                             'provide a manifest containing only supported original encoders')
    if backend == 'paper_port':
        bad={row['model'] for row in rows} - {'DySAT','VGRNN'}
        if bad:
            raise ValueError(f'Paper objective ports supported only for DySAT and VGRNN, not {sorted(bad)}')
    groups = math.ceil(len(rows) / group_size)
    if groups > 50:
        raise ValueError(f'{groups} array elements > 50; increase --group-size')
    array = '0' if pilot else f'0-{groups-1}%{concurrency}'
    cmd = ['sbatch', f'--array={array}', f'--time={time}']
    if after:
        cmd.append(f'--dependency=afterok:{after}')     # start only if the prep job succeeded
    for key, value in [('partition', partition), ('account', account), ('qos', qos)]:
        if value:
            cmd.append(f'--{key}={value}')
    if device == 'cuda':
        cmd.append('--gres=gpu:1' if gpu in ('any', '', None) else f'--gres=gpu:{gpu}:1')
    cmd.append('--export=ALL,' + ','.join([
        f'DPPIN_MANIFEST={manifest}', f'DPPIN_GROUP_SIZE={group_size}',
        f'DPPIN_DEVICE={device}', f'DPPIN_UNIVERSE={universe}', f'DPPIN_BACKEND={backend}',
        f'DPPIN_PROCESSED_ROOT={(ROOT / processed_root)}', f'DPPIN_RESULTS_ROOT={(ROOT / results_root)}',
    ]))
    cmd.append('slurm/train_array.sbatch')
    return cmd, groups, len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='configs/cycle_holdout_manifest.csv')
    parser.add_argument('--processed-root',default='data/processed_cycle_holdout')
    parser.add_argument('--results-root',default='results_cycle_holdout')
    parser.add_argument('--group-size', type=int, default=23)
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--backend', choices=('independent','author','paper_port'), default='independent')
    parser.add_argument('--gpu', default='any', help="Named GPU GRES if verified, otherwise 'any' for gpu:1")
    parser.add_argument('--partition', default=None, help='Optional, omitted by default')
    parser.add_argument('--account', default=None, help='Optional, omitted by default')
    parser.add_argument('--qos', default=None, help='Optional, omitted by default')
    parser.add_argument('--time', default='04:00:00')
    parser.add_argument('--after', default=None, help='Slurm job id of the prep job; array waits for it (afterok)')
    parser.add_argument('--universe', choices=('historical', 'static_all'), default='static_all')
    parser.add_argument('--pilot', action='store_true', help='Submit/plan only array element zero (12 sequential runs)')
    parser.add_argument('--submit', action='store_true', help='Without this flag, print plan only')
    a = parser.parse_args(argv)
    os.chdir(ROOT)
    cmd, groups, total = create_command(
        a.manifest, group_size=a.group_size, concurrency=a.concurrency,
        gpu=a.gpu, partition=a.partition, time=a.time, device=a.device,
        universe=a.universe, account=a.account, qos=a.qos, pilot=a.pilot,
        processed_root=a.processed_root,
        results_root=('results_reference_holdout' if a.backend=='author' and
                      a.results_root=='results_cycle_holdout' else
                      'results_paper_ports' if a.backend=='paper_port' and
                      a.results_root=='results_cycle_holdout' else a.results_root),
        after=a.after, backend=a.backend,
    )
    print(f'{total} runs -> {groups} array elements (max {a.concurrency} running simultaneously)')
    if a.pilot:
        print(f'PILOT ONLY: running element 0 with up to {a.group_size} configurations')
    print(' '.join(cmd), flush=True)
    if not a.submit:
        return
    if a.backend == 'author':
        from dppin.reference_backends import author_provenance
        import json
        gate = ROOT / 'references/parity_report.json'
        if not gate.exists():
            raise RuntimeError('Author source parity has not been checked. Run scripts/check_author_parity.py.')
        checks = {r['name']:r for r in json.loads(gate.read_text())['checks']}
        with open(a.manifest, newline='') as f:
            model_names = {row['model'] for row in csv.DictReader(f)}
        for model in model_names:
            row = checks.get(model)
            if not row or not row.get('passed') or row.get('source') != author_provenance(model):
                raise RuntimeError(f'Author parity missing, failed, or stale for {model}. '
                                   'Re-run scripts/check_author_parity.py with the current source.')
    venv = Path(os.environ.get('TEMPORALNET_VENV', ROOT / '.venv')).expanduser().resolve()
    if not (venv / 'bin/python').is_file():
        raise FileNotFoundError(f'No Python environment at {venv}. '
                                'Set TEMPORALNET_VENV=/absolute/path/to/an/existing/.venv '
                                'or create .venv in this repository.')
    if not a.after:      # with --after the prep job will create the data before the array starts
        with open(a.manifest, newline='') as f:
            for row in csv.DictReader(f):
                if not (ROOT / f'{a.processed_root}_{row.get("network", "causal")}' / f'{row["dataset"]}.npz').is_file():
                    raise FileNotFoundError(f'Missing prepared dataset: {row["dataset"]} (submit with --after <prep job id>)')
    (ROOT / 'logs').mkdir(exist_ok=True)
    print('The concurrency limit applies only to this array; do not submit other arrays concurrently.')
    print(subprocess.check_output(cmd, text=True).strip())


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f'ERROR: {exc}')
