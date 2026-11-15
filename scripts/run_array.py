#!/usr/bin/env python3
"""Replay-safe sequential group within ONE Slurm array element."""
import argparse,csv,math,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def group(manifest,group_index,group_size=23):
    with open(manifest,newline='') as file:
        rows=list(csv.DictReader(file))
    if not rows:raise ValueError('Empty manifest')
    if any(int(row['task_id'])!=i for i,row in enumerate(rows)):
        raise ValueError('task_id must be 0-based and contiguous')
    total=math.ceil(len(rows)/group_size)
    if not 0<=group_index<total:raise IndexError(f'Group {group_index} out of {total}')
    return rows[group_index*group_size:(group_index+1)*group_size]

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True)
    p.add_argument('--group',type=int,required=True);p.add_argument('--group-size',type=int,default=23)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--backend',choices=['independent','author','paper_port'],default='independent')
    p.add_argument('--processed-root', default='data/processed_cycle_holdout')
    p.add_argument('--results-root', default='results_cycle_holdout')
    p.add_argument('--universe',choices=['historical','static_all'],default='static_all')
    args=p.parse_args(argv)
    if args.group_size<=0:raise ValueError('group-size must be positive')
    for r in group(args.manifest,args.group,args.group_size):
        net=r.get('network','causal')
        data=Path(f'{args.processed_root}_{net}')/f'{r["dataset"]}.npz'
        ablation = r.get('input_ablation', 'full')
        if ablation not in ('full','no_topology','no_edge_weight','neither'):
            raise ValueError(f'Invalid manifest input_ablation: {ablation}')
        output = (Path(args.results_root)/net/args.universe/r['dataset']/r['model']/
                  f'ablation_{ablation}'/f'seed{r["seed"]}') if 'input_ablation' in r else (
                  Path(args.results_root)/net/args.universe/r['dataset']/r['model']/f'seed{r["seed"]}')
        if not data.is_file():raise FileNotFoundError(f'Missing dataset {data}')
        # Always invoke the trainer: it validates completed results against
        # the current source data hash, config and implementation version.
        command=[sys.executable,'-m','dppin.cli','train','--data',str(data),
                 '--model',r['model'],'--seed',r['seed'],'--device',args.device,
                 '--universe',args.universe,'--out',str(output),'--resume','auto',
                 '--backend',args.backend,'--input-ablation',ablation]
        print(f'RUN {r["task_id"]}: {net} {r["dataset"]} {r["model"]} seed{r["seed"]}',flush=True)
        subprocess.run(command,cwd=ROOT,check=True)

if __name__=='__main__':main()
