"""One CLI for fetching, preparing, verifying, baselining, training, and collecting."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from .data import NAMES, fetch, process_one, load, dataset_stats
from .candidates import build
from .baselines import BASELINES, run_baseline
from .rules import verify_generator
from .models import MODEL_NAMES, ALL_MODELS
from .protocol import PROTOCOL_ID, TRAIN_SOURCES, VAL_SOURCES, TEST_SOURCES
from .train import train, _write_json_atomic, _clean_numbers
from .evaluation import average_precision


def manifest(path, datasets, models, seeds, networks=('original','causal','hybrid')):
    """One row per run: original (published), causal (no look-ahead) and hybrid
    (original targets, causal inputs) constructions; see README."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    n=0
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['task_id','network','dataset','model','seed'],lineterminator='\n')
        w.writeheader()
        for net in networks:
            for d in datasets:
                for m in models:
                    for seed in seeds:
                        w.writerow(dict(task_id=n,network=net,dataset=d,model=m,seed=seed));n+=1
    return n

def diagnostics(d, doubled=False):
    if doubled:
        # Forensic test ONLY; NEVER feed doubled data into actual model training.
        d=replace(d,edges=[d.edges[t//2] for t in range(36)],
                  expression=d.expression[[t//2 for t in range(36)]])
        selected=range(30,35)
    else:
        selected=range(35)
    rows=[]
    for t in selected:
        c=build(d,t)
        a,b=set(d.edges[t]),set(d.edges[t+1])
        rows.append(dict(dataset=d.name,source_t=t,target_t=t+1,
             original_src=t//2 if doubled else t,original_tgt=(t+1)//2 if doubled else t+1,
             E_t=len(a),E_next=len(b),jaccard=len(a&b)/max(1,len(a|b)),
             candidate_count=len(c.labels),positives=int(c.labels.sum()),
             negatives=int(len(c.labels)-c.labels.sum()),prevalence=c.prevalence,
             coverage=c.coverage,random_added=c.random_negatives,
             AP_current_weight=average_precision(c.labels,c.weights)))
    return rows

def main(argv=None):
    p=argparse.ArgumentParser(description='Correctly aligned DPPIN forecasting on VALAR')
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('fetch');a.add_argument('--raw',default='data/raw/DPPIN')
    a=sub.add_parser('prepare');a.add_argument('--raw',default='data/raw/DPPIN');a.add_argument('--processed',default='data/processed_cycle_holdout_causal');a.add_argument('--dataset',default='all');a.add_argument('--network',choices=('original','causal','hybrid'),default='causal')
    a=sub.add_parser('verify-generator');a.add_argument('--data',required=True);a.add_argument('--strict',action='store_true')
    a=sub.add_parser('check-split');a.add_argument('--processed',default='data/processed_cycle_holdout_causal');a.add_argument('--universe',choices=('static_all','historical'),default='static_all')
    a=sub.add_parser('inspect');a.add_argument('--data',required=True);a.add_argument('--output',default=None);a.add_argument('--forensic-doubled',action='store_true')
    a=sub.add_parser('baseline');a.add_argument('--data',required=True);a.add_argument('--model',choices=BASELINES+('all',),default='all');a.add_argument('--results',default='results_cycle_holdout/causal');a.add_argument('--universe',choices=('historical','static_all'),default='static_all')
    a=sub.add_parser('baseline-batch');a.add_argument('--processed',default='data/processed_cycle_holdout_causal');a.add_argument('--results',default='results_cycle_holdout/causal');a.add_argument('--universe',choices=('historical','static_all'),default='static_all')
    a=sub.add_parser('manifest');a.add_argument('--output',default='configs/cycle_holdout_manifest.csv');a.add_argument('--seeds',default='42,43,44');a.add_argument('--models',default='all');a.add_argument('--datasets',default='all');a.add_argument('--networks',default='original,causal,hybrid')
    a=sub.add_parser('train');a.add_argument('--data',required=True);a.add_argument('--model',choices=ALL_MODELS,default='GCNGRU');a.add_argument('--seed',type=int,default=42);a.add_argument('--results',default=None,help='default results_cycle_holdout/<network>');a.add_argument('--out',default=None)
    a.add_argument('--backend',choices=('independent','author','paper_port'),default='independent',
                   help='author: verified IBM/PyG encoders; paper_port: separately labelled DySAT/VGRNN objective ports (not author parity verified)');
    a.add_argument('--device',choices=('auto','cpu','cuda'),default='auto');a.add_argument('--epochs',type=int,default=80);a.add_argument('--patience',type=int,default=15);a.add_argument('--batches-per-epoch',type=int,default=8);a.add_argument('--hidden',type=int,default=64);a.add_argument('--window',type=int,default=12);a.add_argument('--lr',type=float,default=.001);a.add_argument('--history',type=int,default=12)
    a.add_argument('--pretrain-epochs',type=int,default=40,help='Unsupervised cycle-1 DySAT pretraining epochs (paper_port only)')
    a.add_argument('--kl-weight',type=float,default=.01);a.add_argument('--recon-weight',type=float,default=.1);a.add_argument('--train-candidate-cap',type=int,default=4096);a.add_argument('--protocol-seed',type=int,default=12345)
    a.add_argument('--features',choices=('history_phase','history','expression_only','structure_only','phase_only','raw'),default='history_phase')
    a.add_argument('--universe',choices=('historical','static_all'),default='static_all');a.add_argument('--resume',choices=('auto','require','never'),default='auto')
    a.add_argument('--input-ablation',choices=('full','no_topology','no_edge_weight','neither'),default='full')
    a=sub.add_parser('collect');a.add_argument('--results',default='results_cycle_holdout');a.add_argument('--output',default='results_cycle_holdout/summary.csv')
    a=p.parse_args(argv)
    if a.command=='fetch': fetch(Path(a.raw))
    elif a.command=='prepare':
        names=NAMES if a.dataset=='all' else [a.dataset]
        for name in names:process_one(Path(a.raw),Path(a.processed),name,network=a.network)
    elif a.command=='verify-generator':
        checks=verify_generator(load(Path(a.data)))
        print(json.dumps(checks,indent=2))
        if a.strict and (checks['presence_mismatches'] or checks['weight_mismatches']):
            raise SystemExit('Generator verification mismatches: preparation aborted')
    elif a.command=='check-split':
        for name in NAMES:
            d=load(Path(a.processed)/f'{name}.npz')
            if d.protocol_id != PROTOCOL_ID:
                raise SystemExit(f'{name}: wrong processed-data protocol; regenerate')
            candidates=[build(d,t,universe=a.universe,cap=4096) for t in TRAIN_SOURCES]
            positive=[int(c.labels.sum()) for c in candidates]
            if not any(0<pos<len(c.labels) for pos,c in zip(positive,candidates)):
                raise SystemExit(f'No viable training labels in first cycle for {name} ({d.network_mode}): {positive}')
            print(f'{name} {d.network_mode}: cycle-1 train positives by target t=3..11: {positive}',flush=True)
    elif a.command=='inspect':
        rows=diagnostics(load(Path(a.data)),a.forensic_doubled)
        if a.output:
            target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        else: print(json.dumps(_clean_numbers(rows),indent=2))
    elif a.command in ('baseline','baseline-batch'):
        names=[Path(a.data)] if a.command=='baseline' else [Path(a.processed)/f'{n}.npz' for n in NAMES]
        for source in names:
            d=load(source)
            if d.protocol_id != PROTOCOL_ID:
                raise ValueError(f'Wrong protocol in {source}; rerun preparation')
            models=(BASELINES if a.command=='baseline-batch' or a.model=='all' else [a.model])
            for method in models:
                result=run_baseline(d,method,universe=a.universe)
                target=Path(a.results)/a.universe/d.name/method/'baseline'/'result.json'
                _write_json_atomic(target,_clean_numbers(result))
                print(f'{d.name}/{method}/{a.universe}: AP {result["summary"]["mean_AP"]:.4f}',flush=True)
    elif a.command=='manifest':
        names=NAMES if a.datasets=='all' else a.datasets.split(',')
        models=MODEL_NAMES if a.models=='all' else a.models.split(',')
        networks=a.networks.split(',')
        if (not set(names).issubset(NAMES) or not set(models).issubset(ALL_MODELS)
                or not set(networks).issubset({'causal','original','hybrid'})):
            raise ValueError('Invalid dataset/model/network name')
        print('Wrote',manifest(a.output,names,models,[int(x) for x in a.seeds.split(',')],networks),'runs to',a.output)
    elif a.command=='train':
        d=load(a.data)
        root=Path(a.results) if a.results else (Path('results_reference_holdout') if a.backend=='author' else
                      Path('results_paper_ports') if a.backend=='paper_port' else
                      Path('results_cycle_holdout'))/d.network_mode
        out=Path(a.out) if a.out else root/a.universe/d.name/a.model/f'seed{a.seed}'
        train(d,model_name=a.model,seed=a.seed,outdir=out,device=a.device,
              epochs=a.epochs,patience=a.patience,batches_per_epoch=a.batches_per_epoch,
              hidden=a.hidden,window=a.window,lr=a.lr,kl_weight=a.kl_weight,recon_weight=a.recon_weight,
              train_candidate_cap=a.train_candidate_cap,protocol_seed=a.protocol_seed,
              history=a.history,feature_mode=a.features,universe=a.universe,resume=a.resume,
              backend=a.backend,pretrain_epochs=a.pretrain_epochs,input_ablation=a.input_ablation)
    elif a.command=='collect':
        rows=[]
        for source in sorted(Path(a.results).rglob('result.json')):
            j=json.loads(source.read_text())
            if j.get('protocol', {}).get('id') != PROTOCOL_ID:
                raise ValueError(f'Unexpected evaluation protocol in {source}')
            rows.append(dict(protocol_id=PROTOCOL_ID,network=j.get('network_mode'),dataset=j['dataset'],model=j['model'],seed=j.get('seed'),
                             universe=j.get('universe',j.get('config',{}).get('universe','historical')),
                             **j['summary'],result_path=str(source)))
        if not rows: raise FileNotFoundError('No results to collect')
        target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('w',newline='') as f:
            keys=list(dict.fromkeys(k for row in rows for k in row));w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
        print(f'Collected {len(rows)} runs to {target}')

if __name__=='__main__':main()
