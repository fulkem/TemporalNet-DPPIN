#!/usr/bin/env python3
"""Single entry point for the manuscript-aligned DPPIN research study.

No pilot directory/waves: one CPU preparation job, one dependency-gated GPU array.
This command does NOT claim a biological discovery or directly submit by default.
"""
from __future__ import annotations
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def plan_and_maybe_submit(args, submit=False):
    from dppin.cli import manifest
    from dppin.data import NAMES
    from dppin.models import MODEL_NAMES
    from submit import create_command

    if submit and not args.allow_independent_models:
        raise RuntimeError(
            'The full manuscript array currently contains independent DySAT/VGRNN and custom '
            'GCN/GAT composites. Author-original training objectives have NOT been verified. '
            'Use scripts/check_author_parity.py first; to explicitly run the historical '
            'independent benchmark nevertheless, pass --allow-independent-models.')
    if submit and args.device=='cuda':
        import torch
        if torch.version.cuda is None:
            raise RuntimeError('Installed torch is CPU-only; install a compatible CUDA wheel on the login node before submission')
    raw=ROOT/'data/raw/DPPIN'
    if submit and not (raw/'DPPIN-Babu/Node_Features.txt').exists():
        raise FileNotFoundError(f'DPPIN raw data not available: {raw}; run python -m dppin.cli fetch')
    if submit and not (ROOT/'.venv/bin/python').exists():
        raise FileNotFoundError('Create and activate .venv before submitting')

    path=ROOT/'configs/cycle_holdout_manifest.csv'
    n=manifest(path,NAMES,MODEL_NAMES,[int(x) for x in args.seeds.split(',')],('original','causal','hybrid'))
    cmd,groups,total=create_command(path,group_size=args.group_size,concurrency=args.concurrency,
        gpu=args.gpu,partition=args.partition,account=args.account,qos=args.qos,
        time=args.time,device=args.device,universe=args.universe)
    print('Based on Conference_Template_TemporalNet: 12 DPPIN datasets, 3 constructions,',len(MODEL_NAMES),'models.')
    print('Targets train 3..11; validation 12..23; testing 24..35. Every t predicts t+1.')
    print(f'Actual workload: {n} model configurations, {groups} Slurm elements, at most {args.concurrency} concurrent.')
    print('GPU allocation:',next((c for c in cmd if c.startswith('--gres=')),'none (CPU)'))
    if not submit:
        print('DRY PLAN ONLY. Nothing submitted. Use --submit to schedule preparation and training.')
        return
    if groups>50:raise RuntimeError('Slurm limit exceeded')
    prepare=['sbatch','--parsable']
    for option,value in (('partition',args.partition),('account',args.account),('qos',args.qos)):
        if value:prepare.append(f'--{option}={value}')
    prepare.append('slurm/prepare_baselines.sbatch')
    (ROOT/'logs').mkdir(exist_ok=True)
    jid=subprocess.check_output(prepare,text=True,cwd=ROOT).strip().split(';')[0]
    if not jid.isdigit():raise RuntimeError(f'Unexpected Slurm preparation job id: {jid}')
    print('Preparation queued:',jid,flush=True)
    # Avoid a second manifest refresh; hand in the same verified path.
    training_cmd=[sys.executable,'scripts/submit.py', '--manifest',str(path),
                  '--device',args.device,'--gpu',args.gpu,'--time',args.time,
                  '--group-size',str(args.group_size),'--concurrency',str(args.concurrency),
                  '--universe',args.universe,'--after',jid,'--submit']
    for opt,value in (('partition',args.partition),('account',args.account),('qos',args.qos)):
        if value:training_cmd.extend([f'--{opt}',value])
    subprocess.run(training_cmd,cwd=ROOT,check=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submit',action='store_true',help='Without this flag only print plan')
    p.add_argument('--allow-independent-models',action='store_true',
                   help='Explicitly authorize the old non-author-certified model suite')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--gpu',default='ampere_a40')
    p.add_argument('--partition',default='ai')
    p.add_argument('--account',default=None)
    p.add_argument('--qos',default=None)
    p.add_argument('--time',default='06:00:00',help='New cycle-heldout timing is unmeasured; adjust if necessary')
    p.add_argument('--concurrency',type=int,default=8)
    p.add_argument('--group-size',type=int,default=23)
    p.add_argument('--seeds',default='42,43,44')
    p.add_argument('--universe',choices=('static_all','historical'),default='static_all')
    a=p.parse_args(argv)
    plan_and_maybe_submit(a,submit=a.submit)

if __name__=='__main__':main()
