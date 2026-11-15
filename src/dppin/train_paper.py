"""Separated paper-objective training path for modern DySAT and VGRNN ports.

No author-original status is claimed. In particular this is not the common
supervised-model comparison: DySAT has two separate optimization stages,
whereas VGRNN minimizes an MC estimate of its observed-graph ELBO.
"""
from __future__ import annotations
import csv
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .protocol import FIRST_SOURCE, TRAIN_END, TRAIN_SOURCES, VAL_SOURCES, TEST_SOURCES, PROTOCOL_ID
from .models import Graph
from .data import features_for_protocol
from .candidates import build
from .paper_ports import DySATPaperPort, VGRNNPaperPort, PORT_VERSION, PORT_MODELS
from .evaluation import average_precision, summarize_step, aggregate_steps, select_threshold
from .train import (seed_everything, edges_as_array, tensorize_candidates, _save_checkpoint_atomic,
                    _write_json_atomic, _clean_numbers, python_environment)


def port_provenance(model):
    from .reference_backends import ROOT
    path = Path(__file__).resolve().parent / 'paper_ports.py'
    lock = ROOT / 'references' / 'author_revisions.json'
    pinned = json.loads(lock.read_text()) if lock.exists() else {}
    if model not in PORT_MODELS:
        raise ValueError(model)
    return {'backend': 'paper_port', 'model_source': 'DySAT' if model=='DySAT' else 'VGRNN',
            'upstream_revision': pinned.get(model), 'port_source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'parity_status': 'NOT NUMERICALLY AUTHOR VERIFIED', 'port_spec': PORT_VERSION}


def run_one(dataset, model_name, seed=42, outdir=None, device='cuda', epochs=80,
            patience=15, batches_per_epoch=8, hidden=64, window=12, lr=1e-3,
            train_candidate_cap=4096, protocol_seed=12345, feature_mode='history_phase',
            history=12, universe='static_all', resume='auto', pretrain_epochs=40):
    if model_name not in PORT_MODELS:
        raise ValueError(f'Paper port unsupported for model: {model_name}')
    if dataset.steps != 36 or (dataset.network_mode in ('original','causal','hybrid') and dataset.protocol_id != PROTOCOL_ID):
        raise ValueError('Incorrect processed-data protocol')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, unavailable')
    if not (epochs > 0 and pretrain_epochs > 0 and patience > 0 and 1 <= window <= 35 and batches_per_epoch > 0):
        raise ValueError('Invalid training settings')
    if resume not in ('auto', 'require', 'never'):
        raise ValueError('Invalid resume mode')
    device=torch.device(device)
    seed_everything(seed)
    outdir=Path(outdir or Path('results_paper_ports')/dataset.network_mode/universe/dataset.name/model_name/f'seed{seed}')
    outdir.mkdir(parents=True,exist_ok=True)
    x=torch.as_tensor(features_for_protocol(dataset,feature_mode,history=history,train_end=TRAIN_END),dtype=torch.float32,device=device)
    graphs=[Graph(edges_as_array(dataset,t),dataset.n,device) for t in range(35)]
    train={t:build(dataset,t,protocol_seed=protocol_seed,cap=train_candidate_cap,universe=universe) for t in TRAIN_SOURCES}
    viable=[t for t,v in train.items() if 0<int(v.labels.sum())<len(v.labels)]
    if not viable:raise ValueError('No first-cycle positive training targets')
    val={t:build(dataset,t,protocol_seed=protocol_seed,universe=universe) for t in VAL_SOURCES}
    test={t:build(dataset,t,protocol_seed=protocol_seed,universe=universe) for t in TEST_SOURCES}
    provenance=port_provenance(model_name)
    model=(DySATPaperPort(x.shape[-1],hidden) if model_name=='DySAT'
           else VGRNNPaperPort(x.shape[-1],hidden)).to(device)
    params={'backend':'paper_port','port_spec':PORT_VERSION,'source_sha256':dataset.source_hash,
            'network_mode':dataset.network_mode,'protocol_id':PROTOCOL_ID,'model_backend':provenance,
            'epochs':epochs,'pretrain_epochs':pretrain_epochs,'patience':patience,
            'batches_per_epoch':batches_per_epoch,'hidden':hidden,'window':window,'lr':lr,
            'train_candidate_cap':train_candidate_cap,'protocol_seed':protocol_seed,
            'features':feature_mode,'history':history,'universe':universe}
    final=outdir/'result.json'
    if final.exists():
        j=json.loads(final.read_text())
        if (j.get('config')!=params or j.get('model')!=model_name or j.get('seed')!=seed):
            raise ValueError(f'Incompatible result at {final}; preserve old result elsewhere')
        print(f'Already complete: {final}')
        return j

    def window_idx(t):return list(range(max(FIRST_SOURCE,t-window+1),t+1))
    def score(t,candidate):
        idx=window_idx(t); pair,w,_=tensorize_candidates(candidate,device)
        with torch.no_grad():return model([graphs[u] for u in idx],x,idx,pair,w).sigmoid().cpu().numpy()
    def val_ap():
        model.eval()
        vals=[average_precision(val[t].labels,score(t,val[t])) for t in VAL_SOURCES]
        return float(np.nanmean(vals)) if np.isfinite(vals).any() else -float('inf')

    def optimizer_for_stage(stage):
        if model_name=='DySAT':
            for p in model.encoder.parameters():p.requires_grad_(stage=='pretrain')
            for p in model.decoder.parameters():p.requires_grad_(stage=='fit')
        return torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=lr)

    # Stages are separated so the original DySAT-style unsupervised context
    # objective cannot absorb future labels through a joint supervised loss.
    stages=[('pretrain',pretrain_epochs),('fit',epochs)] if model_name=='DySAT' else [('elbo',epochs)]
    with (outdir/'history.csv').open('a' if (outdir/'history.csv').exists() else 'w',newline='') as fh:
        writer=csv.writer(fh)
        if fh.tell()==0:writer.writerow(['stage','epoch','mean_train_objective','mean_validation_AP'])
        best_ap=-float('inf');best_epoch=-1;bad=0
        for stage,stage_epochs in stages:
            latest=outdir/f'{stage}_last.pt'
            if resume=='require' and not latest.exists() and not (outdir/f'{stage}_done.pt').exists():
                raise FileNotFoundError(latest)
            optim=optimizer_for_stage(stage)
            start_epoch=0
            done=outdir/f'{stage}_done.pt'
            if done.exists() and resume!='never':
                state=torch.load(done,map_location=device,weights_only=False)
                if state['config']!=params:raise ValueError('Completed stage belongs to different experiment')
                model.load_state_dict(state['model_state']);continue
            if latest.exists() and resume!='never':
                state=torch.load(latest,map_location=device,weights_only=False)
                if state['config']!=params:raise ValueError('Restart stage belongs to different experiment')
                model.load_state_dict(state['model_state']);optim.load_state_dict(state['optimizer_state'])
                start_epoch=state['epoch']+1
                torch.set_rng_state(state['rng_cpu'].cpu())
                if device.type=='cuda' and state['rng_cuda'] is not None:
                    torch.cuda.set_rng_state_all(state['rng_cuda'])
                best_ap=state['best_ap'];best_epoch=state['best_epoch'];bad=state['bad']
            for epoch in range(start_epoch,stage_epochs):
                if stage!='pretrain' and bad>=patience:break
                model.train()
                rng=np.random.default_rng(seed*1000003+epoch+(0 if stage=='pretrain' else 99173))
                times=(list(range(FIRST_SOURCE,TRAIN_END+1)) if stage=='pretrain' else viable)
                sampled=rng.choice(times,size=batches_per_epoch,replace=True)
                losses=[]
                for tt in sampled:
                    t=int(tt);idx=window_idx(t)
                    optim.zero_grad(set_to_none=True)
                    if stage=='pretrain':
                        loss=model.context_loss([graphs[i] for i in idx],x,idx)
                    elif stage=='elbo':
                        loss,_=model.elbo_loss([graphs[i] for i in idx],x,idx)
                    else:
                        pair,w,y=tensorize_candidates(train[t],device)
                        loss=F.binary_cross_entropy_with_logits(
                            model([graphs[i] for i in idx],x,idx,pair,w),y)
                    if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite {stage} loss at t={t}')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.)
                    optim.step();losses.append(float(loss.detach().cpu()))
                v=val_ap() if stage!='pretrain' else float('nan')
                if stage!='pretrain':
                    if v>best_ap+1e-6:
                        best_ap=v;best_epoch=epoch;bad=0
                        _save_checkpoint_atomic(outdir/'best.pt',{'model_state':model.state_dict(),
                                        'epoch':epoch,'stage':stage,'config':params,'val_AP':v})
                    else:bad+=1
                writer.writerow([stage,epoch,float(np.mean(losses)),v]);fh.flush()
                state={'model_state':model.state_dict(),'optimizer_state':optim.state_dict(),
                    'epoch':epoch,'stage':stage,'config':params,'best_ap':best_ap,
                    'best_epoch':best_epoch,'bad':bad,'rng_cpu':torch.get_rng_state(),
                    'rng_cuda':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
                _save_checkpoint_atomic(latest,state)
                _save_checkpoint_atomic(outdir/'last.pt',state)
                print(f'{model_name}/{dataset.name}: {stage} {epoch} loss={np.mean(losses):.4f} val={v:.4f}',flush=True)
            _save_checkpoint_atomic(done,{'model_state':model.state_dict(),'config':params})
        if not (outdir/'best.pt').exists():raise RuntimeError('No finite validation AP; no best.pt saved')

    ck=torch.load(outdir/'best.pt',map_location=device,weights_only=False)
    best_epoch = ck['epoch']
    best_ap = ck['val_AP']
    model.load_state_dict(ck['model_state']);model.eval()
    validation_scores=[score(t,val[t]) for t in VAL_SOURCES]
    threshold=select_threshold([val[t].labels for t in VAL_SOURCES],validation_scores)
    steps=[summarize_step(t,test[t],score(t,test[t]),threshold) for t in TEST_SOURCES]
    report={'dataset':dataset.name,'model':model_name,'seed':seed,
            'source_sha256':dataset.source_hash,'network_mode':dataset.network_mode,
            'model_backend':provenance,'device':str(device),'implementation':PORT_VERSION,
            'protocol':{'id':PROTOCOL_ID,'train_target_t':[3,11],
                 'validation_target_t':[12,23],'test_target_t':[24,35],
                 'normalization_t':[0,TRAIN_END],'test_mode':'rolling_one_step_ahead'},
            'config':params,'best_epoch':best_epoch,'best_validation_AP':best_ap,
            'parameter_count':sum(p.numel() for p in model.parameters()),
            'threshold':threshold,'environment':python_environment(),
            'steps':steps,'summary':aggregate_steps(steps)}
    _write_json_atomic(final,_clean_numbers(report))
    print(f'COMPLETE paper_port/{model_name}/{dataset.name}/seed{seed}: AP={report["summary"]["mean_AP"]:.4f}',flush=True)
    return report
