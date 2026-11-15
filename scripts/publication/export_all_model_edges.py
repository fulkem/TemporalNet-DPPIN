#!/usr/bin/env python3
"""Read-only, all-architecture edge prediction replay for TemporalNet.

One job = one (network, dataset); 7 models x 3 seeds. Writes summary metrics for
all twelve held-out targets and gzipped *selected* candidate edges at focus targets.
Unlike full-score archives, selected edge rows need much less shared disk space.
Run --task-index 0..35, or --models/--seeds/--focus to reduce scope.

Safety: refuses absent checkpoints, stale source hashes, mismatched protocol,
wrong model backend, and scored AP inconsistent with stored results.
"""
from __future__ import annotations
import argparse,csv,gzip,json,os,tempfile,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from dppin.data import NAMES, load, features_for_protocol
from dppin.candidates import build
from dppin.evaluation import average_precision
from dppin.models import LinkModel
from dppin.paper_ports import DySATPaperPort,VGRNNPaperPort
from dppin.protocol import PROTOCOL_ID, TRAIN_END, FIRST_SOURCE, TEST_SOURCES
from dppin.train import graph_inputs, tensorize_candidates

NETS=('original','causal','hybrid')
MODELS=('GCNGRU','GATGRU','GConvGRU','EvolveGCNH','EvolveGCNO','DySAT','VGRNN')
ROOTS={'GCNGRU':'results_composite_holdout','GATGRU':'results_composite_holdout',
       'GConvGRU':'results_reference_holdout','EvolveGCNH':'results_reference_holdout',
       'EvolveGCNO':'results_reference_holdout','DySAT':'results_paper_ports','VGRNN':'results_paper_ports'}
FIELDS=('network','dataset','model','seed','condition','target_t','phase','u','v','gene_u','gene_v','class',
        'label','current_input_edge','source_edge_weight','previous_cycle_edge','score','rank',
        'selected_topK','target_pos_K','observed_input_degree_u','observed_input_degree_v')


def check_result(obj, dataset, model,seed,condition="full"):
    p=obj.get('protocol',{});cfg=obj.get('config',{})
    if (p.get('id') != PROTOCOL_ID or p.get('train_target_t') != [3,11] or
        p.get('validation_target_t')!=[12,23] or p.get('test_target_t')!=[24,35]):
        raise ValueError('Wrong train/val/test cycle protocol')
    if obj.get('network_mode')!=dataset.network_mode or obj.get('source_sha256')!=dataset.source_hash:
        raise ValueError('Dataset checksum or construction mismatch')
    if obj.get('model')!=model or int(obj.get('seed'))!=seed:
        raise ValueError('Wrong model/seed checkpoint')
    if cfg.get('universe')!='static_all':raise ValueError('Wrong candidate universe')
    backend=obj.get('model_backend',{}).get('backend')
    expected='paper_port' if model in ('DySAT','VGRNN') else 'author' if model in ('GConvGRU','EvolveGCNH','EvolveGCNO') else 'independent'
    if backend!=expected:raise ValueError(f'Backend mismatch {model}: {backend} != {expected}')
    if obj.get('input_ablation','full')!=condition or cfg.get('input_ablation','full')!=condition:
        raise ValueError(f'Wrong trained information condition: expected {condition}')
    if backend!='paper_port' and cfg.get('normalization_end')!=TRAIN_END:raise ValueError('Normalization not first-cycle-only')
    steps=obj.get('steps',[])
    if len(steps)!=12 or [(s['source_t'],s['target_t']) for s in steps]!=[(t,t+1) for t in TEST_SOURCES]:
        raise ValueError('Wrong test step chronology')
    return cfg,backend


def load_model(dataset, model,seed,root,device,condition="full"):
    run=Path(root)/dataset.network_mode/'static_all'/dataset.name/model
    if condition!='full':run=run/f'ablation_{condition}'
    run=run/f'seed{seed}'
    obj=json.loads((run/'result.json').read_text())
    cfg,backend=check_result(obj,dataset,model,seed,condition)
    ck=torch.load(run/'best.pt',map_location=device,weights_only=False)
    if ck['config']!=cfg or int(ck['epoch'])!=int(obj['best_epoch']):
        raise ValueError(f'Saved best checkpoint is not selected result at {run}')
    x=torch.as_tensor(features_for_protocol(dataset,cfg['features'],history=int(cfg['history']),train_end=TRAIN_END),
                      dtype=torch.float32,device=device)
    if backend=='paper_port':
        net=(DySATPaperPort(x.shape[-1],int(cfg['hidden'])) if model=='DySAT'
             else VGRNNPaperPort(x.shape[-1],int(cfg['hidden']))).to(device)
    else:
        net=LinkModel(model,in_dim=x.shape[-1],hidden=int(cfg['hidden']),backend=backend,
                      kl_weight=cfg['kl_weight'],recon_weight=cfg['recon_weight']).to(device)
    net.load_state_dict(ck['model_state'],strict=True);net.eval()
    return net,x,graph_inputs(dataset,device,condition),cfg,obj,backend


def rank(scores,keys):
    s=np.asarray(scores,dtype=np.float64)
    if not np.isfinite(s).all():raise FloatingPointError('Nonfinite scores')
    ord=np.lexsort((keys,-s));res=np.empty(len(ord),dtype=np.int64);res[ord]=np.arange(1,len(ord)+1)
    return res


def classify(candidate):
    y=candidate.labels.astype(bool);now=candidate.is_current;hist=candidate.is_historical
    label=np.full(len(y),'absent',dtype=object)
    label[y & now]='persistent'
    label[y & ~now & hist]='reappearing'
    label[y & ~now & ~hist]='first_appearance'
    label[~y & now]='disappearing'
    return label


def evaluate_one(d,mod,x,graphs,cfg,report,backend,device,t,focus,all_pairs=False,tol=0.005,condition="full"):
    can=build(d,t,universe='static_all',protocol_seed=int(cfg['protocol_seed']))
    idx=list(range(max(FIRST_SOURCE,t-int(cfg['window'])+1),t+1))
    pair,weight,_=tensorize_candidates(can,device,condition)
    with torch.no_grad():
        r=mod([graphs[j] for j in idx],x,idx,pair,weight)
        logits=r[0] if isinstance(r,tuple) else r
        score=logits.sigmoid().cpu().numpy()
    ap=average_precision(can.labels,score)
    expected=float(report['steps'][t-23]['AP'])
    if abs(ap-expected)>tol:raise ValueError(f'Checkpoint replay differs: {d.name}/{report["model"]} t={t+1}: {ap:.6g} vs {expected:.6g}')
    y=can.labels.astype(int);K=int(y.sum());keys=can.pairs[:,0].astype(np.int64)*d.n+can.pairs[:,1]
    ranks=rank(score,keys);selected=ranks<=K;types=classify(can)
    classes={c:dict(total=int((types==c).sum()),selected=int((selected&(types==c)).sum()))
             for c in ('persistent','reappearing','first_appearance','disappearing','absent')}
    stats=dict(network=d.network_mode,dataset=d.name,model=report['model'],seed=report['seed'],condition=condition,
               source_t=t,target_t=t+1,phase=(t+1)%12,n_candidates=len(y),positives=K,
               prevalence=float(y.mean()),AP=ap,precision_at_K=float((selected & (y==1)).sum()/max(1,K)),
               false_positives_at_K=int((selected & (y==0)).sum()),
               disappearing_FP_at_K=int((selected & (types=='disappearing')).sum()),
               absent_FP_at_K=int((selected & (types=='absent')).sum()),
               persistent_TP_at_K=int((selected & (types=='persistent')).sum()),
               reappearing_TP_at_K=int((selected & (types=='reappearing')).sum()),
               first_appearance_TP_at_K=int((selected & (types=='first_appearance')).sum()),
               edge_class_counts=json.dumps(classes,sort_keys=True))
    if not focus:return stats,[]
    include=np.ones(len(y),dtype=bool) if all_pairs else selected | y.astype(bool)
    deg=np.zeros(d.n,dtype=int)
    for key in d.inputs[t]:
        u,v=divmod(int(key),d.n);deg[u]+=1;deg[v]+=1
    prior=d.inputs[t-12] if t>=12 else {}
    kept=[]
    for j in np.flatnonzero(include):
        u,v=map(int,can.pairs[j]);k=int(keys[j])
        kept.append(dict(network=d.network_mode,dataset=d.name,model=report['model'],seed=report['seed'],condition=condition,
             target_t=t+1,phase=(t+1)%12,u=u,v=v,gene_u=str(d.names[u]),gene_v=str(d.names[v]),
             **{'class':str(types[j])},label=int(y[j]),current_input_edge=int(can.is_current[j]),
             source_edge_weight=float(can.weights[j]),previous_cycle_edge=int(k in prior),
             score=float(score[j]),rank=int(ranks[j]),selected_topK=int(selected[j]),target_pos_K=K,
             observed_input_degree_u=int(deg[u]),observed_input_degree_v=int(deg[v])))
    return stats,kept


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-index',type=int,required=True,help='0..35: one network x static-PPI dataset')
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    p.add_argument('--models',default=','.join(MODELS))
    p.add_argument('--controls',choices=('none','no_topology','all'),default='all',
                   help='Replay independent matched GCN/GAT controls (already trained)')
    p.add_argument('--seeds',default='42,43,44')
    p.add_argument('--focus-targets',default='27,28,31,32,33,34',help='Expensive per-edge records only for these targets')
    p.add_argument('--all-pairs',action='store_true',help='Export full static universe at focus targets (large)')
    p.add_argument('--root',default='.')
    p.add_argument('--output',default='results_publication/all_model_edges')
    args=p.parse_args(argv)
    if not 0<=args.task_index<36:p.error('--task-index must be 0..35')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA allocation unavailable')
    root=Path(args.root);network=NETS[args.task_index//12];ds=NAMES[args.task_index%12]
    d=load(root/f'data/processed_cycle_holdout_{network}/{ds}.npz')
    if d.protocol_id!=PROTOCOL_ID or d.network_mode!=network:raise ValueError('Bad processed protocol')
    models=tuple(args.models.split(','));seeds=[int(s) for s in args.seeds.split(',')]
    if any(m not in MODELS for m in models):p.error('Unknown model')
    focus={int(v) for v in args.focus_targets.split(',') if v}
    if focus-set(range(24,36)):p.error('focus targets must belong to 24..35')
    folder=root/args.output/network/ds
    folder.mkdir(parents=True,exist_ok=True)
    status=[]
    for model in models:
      conditions=['full']
      if model in ('GCNGRU','GATGRU'):
        if args.controls=='no_topology':conditions+=['no_topology']
        if args.controls=='all':conditions+=['no_topology','no_edge_weight','neither']
      for condition in conditions:
       for seed in seeds:
        base=folder/f'{model}_{condition}_seed{seed}'
        metric=base.with_suffix('.transitions.csv')
        edges=base.with_suffix('.edges.csv.gz')
        if metric.exists() or edges.exists():raise FileExistsError(f'Already exists, refusing to overwrite: {base}')
        model_root=(root/'results_matched_controls' if condition!='full' else root/ROOTS[model])
        net,x,graphs,cfg,obj,backend=load_model(d,model,seed,model_root,args.device,condition)
        metrics=[];selected=[]
        for t in TEST_SOURCES:
            stat,edge=evaluate_one(d,net,x,graphs,cfg,obj,backend,args.device,t,t+1 in focus,args.all_pairs,condition=condition)
            metrics.append(stat);selected.extend(edge)
        with metric.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
        with gzip.open(edges,'wt',newline='') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(selected)
        status.append(dict(model=model,condition=condition,seed=seed,metric_file=metric.name,edge_file=edges.name,
                           selected_rows=len(selected),replayed_steps=12,backend=backend))
        print(f'{network}/{ds} {model}/{condition} seed{seed}: 12 AP replays; {len(selected)} edge rows',flush=True)
    (folder/'status.json').write_text(json.dumps(dict(network=network,dataset=ds,
                       protocol=PROTOCOL_ID,source_hash=d.source_hash,models=status,focus_targets=sorted(focus)),indent=2))
if __name__=='__main__':main()
