#!/usr/bin/env python3
"""Frozen-checkpoint mechanism probes on fixed cycle-3 targets and static candidates.

No retraining, no claim that perturbation effects isolate causal mechanisms.
Probe 4 channels: full, edge-weight-zero, topology-zero, both-zero.
The trained model is loaded unmodified from best.pt; zeroing is only at test time.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from dppin.data import load,features_for_protocol
from dppin.models import Graph,LinkModel
from dppin.candidates import build
from dppin.evaluation import average_precision
from dppin.protocol import TEST_SOURCES,TRAIN_END,FIRST_SOURCE,PROTOCOL_ID
from dppin.train import edges_as_array

CONDITIONS=('full','no_weight','no_topology','no_both')

def score_channel_perturbation(model,graphs,x,candidate,t,window,condition,device):
    times=list(range(max(FIRST_SOURCE,t-window+1),t+1))
    source_graphs=([Graph(np.empty((0,2),dtype=np.int64),graphs[0].n,device) for _ in times]
                   if condition in ('no_topology','no_both') else [graphs[j] for j in times])
    pairs=torch.as_tensor(candidate.pairs,device=device,dtype=torch.long)
    weights=torch.as_tensor(candidate.weights,device=device,dtype=torch.float32)
    if condition in ('no_weight','no_both'):weights=torch.zeros_like(weights)
    with torch.no_grad():
        logits,_=model(source_graphs,x,times,pairs,weights)
    return logits.sigmoid().cpu().numpy()


def evaluate(d,run,device='cpu',universe='static_all'):
    obj=json.loads((Path(run)/'result.json').read_text())
    if obj['protocol']['id']!=PROTOCOL_ID or d.protocol_id!=PROTOCOL_ID:
        raise ValueError('Wrong chronological protocol')
    if obj['source_sha256']!=d.source_hash or obj['network_mode']!=d.network_mode:
        raise ValueError('Incompatible dataset/checkpoint')
    if obj['config']['universe']!=universe:raise ValueError('Universe mismatch')
    if obj.get('model_backend',{}).get('backend') not in ('author','independent'):
        raise ValueError('Paper-objective ports require a dedicated inference adapter')
    cfg=obj['config']; device=torch.device(device)
    x=torch.as_tensor(features_for_protocol(d,cfg['features'],history=cfg['history'],train_end=TRAIN_END),device=device)
    gs=[Graph(edges_as_array(d,t),d.n,device) for t in range(35)]
    model=LinkModel(obj['model'],hidden=cfg['hidden'],in_dim=x.shape[-1],
                    backend=obj['model_backend']['backend'],
                    kl_weight=cfg['kl_weight'],recon_weight=cfg['recon_weight']).to(device)
    weights=torch.load(Path(run)/'best.pt',map_location=device,weights_only=False)
    if weights['config']!=cfg:raise ValueError('Checkpoint configuration mismatch')
    model.load_state_dict(weights['model_state'],strict=True);model.eval()
    out=[]
    for t in TEST_SOURCES:
        c=build(d,t,universe=universe)
        for cond in CONDITIONS:
            p=score_channel_perturbation(model,gs,x,c,t,cfg['window'],cond,device)
            out.append(dict(dataset=d.name,network=d.network_mode,model=obj['model'],seed=obj['seed'],
                            t=t,target=t+1,condition=cond,ap=average_precision(c.labels,p),
                            n_candidates=len(c.labels),positives=int(c.labels.sum()),
                            prevalence=c.prevalence,protocol=PROTOCOL_ID))
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='GConvGRU')
    p.add_argument('--network',choices=('original','causal','hybrid'),default='causal')
    p.add_argument('--processed-root',default='data/processed_cycle_holdout')
    p.add_argument('--results-root',default='results_reference_holdout')
    p.add_argument('--output',default='results_publication/checkpoint_ablation.csv')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--seeds',default='42,43,44')
    args=p.parse_args(argv)
    files=sorted(Path(f'{args.processed_root}_{args.network}').glob('*.npz'))
    if len(files)!=12:raise RuntimeError('Expected 12 prepared datasets')
    rows=[]
    for f in files:
        d=load(f)
        for seed in args.seeds.split(','):
            r=Path(args.results_root)/args.network/'static_all'/d.name/args.model/f'seed{seed}'
            if not (r/'result.json').exists():raise FileNotFoundError(r/'result.json')
            rows.extend(evaluate(d,r,device=args.device))
            print(f'{d.name} seed{seed} done',flush=True)
    o=Path(args.output);o.parent.mkdir(parents=True,exist_ok=True)
    with o.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(f'Wrote {len(rows)} rows -> {o}')

if __name__=='__main__':main()
