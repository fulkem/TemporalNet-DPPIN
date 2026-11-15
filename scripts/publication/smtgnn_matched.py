#!/usr/bin/env python3
"""Matched cycle-held-out SM-TGNN with *unaltered author TGNNMEM class*.

Author's class is extracted from the user's pinned ZIP (not redistributed).
The experiment harness necessarily ADAPTS training/memory policy: teacher-forced
observed input graphs only, frozen parameters during validation/test, matching
static_all candidates, first-cycle-only parameter learning.
"""
from __future__ import annotations
import argparse, ast, csv, hashlib, json, math, os, random, tempfile, zipfile
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss
from dppin.data import load as load_data, features_for_protocol
from dppin.candidates import build
from dppin.protocol import TRAIN_SOURCES, VAL_SOURCES, TEST_SOURCES, TRAIN_END, PROTOCOL_ID
from dppin.evaluation import average_precision, select_threshold, summarize_step, aggregate_steps

VERSION='smtgnn-author-class-matched-cycle-v1'


def source_code(zippath):
    with zipfile.ZipFile(zippath) as z:
        candidates=[n for n in z.namelist() if n.endswith('/models.py') or n=='models.py']
        if len(candidates)!=1:
            raise ValueError(f'Expected one author models.py, found {candidates}')
        code=z.read(candidates[0]); archive_hash=hashlib.sha256(Path(zippath).read_bytes()).hexdigest()
        return code, {'archive_sha256':archive_hash,'models_sha256':hashlib.sha256(code).hexdigest(),
                      'source_file':candidates[0],'source_class':'TGNNMEM'}


def load_author_model_class(zippath):
    """Use the authors' exact class AST, isolating their other legacy imports.

    Avoid replacing their class with a lookalike, while using supported modern
    PyG imports (the archived module imports unrelated old temporal layers).
    """
    from torch_geometric.nn import GCNConv, Linear
    code,prov=source_code(zippath)
    tree=ast.parse(code.decode('utf-8-sig'))
    classes=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='TGNNMEM']
    if len(classes)!=1:raise ValueError('Original TGNNMEM class not found exactly once')
    namespace={'torch':torch,'F':F,'nn':nn,'Linear':Linear,'GCNConv':GCNConv,
               'defaultdict':defaultdict,'BCEWithLogitsLoss':BCEWithLogitsLoss}
    module=ast.fix_missing_locations(ast.Module(body=classes,type_ignores=[]))
    exec(compile(module,str(zippath)+':models.py','exec'),namespace)
    return namespace['TGNNMEM'],prov


def build_observed(d,device):
    output=[]
    for t in range(d.steps):
        edge_keys=sorted(d.inputs[t])
        if edge_keys:
            pairs=torch.tensor([(int(k//d.n),int(k%d.n)) for k in edge_keys],device=device,dtype=torch.long)
            edge_index=torch.cat((pairs.T,pairs.flip(1).T),dim=1)
            wt=torch.tensor([d.inputs[t][k] for k in edge_keys],dtype=torch.float32,device=device)
            edge_weight=torch.cat((wt,wt),dim=0)
        else:
            pairs=torch.empty((0,2),device=device,dtype=torch.long)
            edge_index=torch.empty((2,0),device=device,dtype=torch.long)
            edge_weight=torch.empty((0,),device=device,dtype=torch.float32)
        output.append((edge_index,edge_weight,pairs.T.contiguous()))
    return output


def predict_logits(model,x,graphs,t,pairs,first_source=2):
    """Deterministically rebuild state from OBSERVED input snapshots <=t.

    Does not read d.edges[t+1], candidate labels, or any later snapshot. Labels
    for future/validation/test targets never update memory. Source graph at t
    is observable and may update memory before predicting target t+1.
    """
    model.state_memory.clear()
    with torch.no_grad():
        for s in range(first_source,t+1):
            ei,ew,seen=graphs[s]
            _,_,sid=model(x[s],ei,ew,edge_label_index=seen)
            if seen.shape[1]:
                model.update_memory(seen,torch.ones(seen.shape[1],device=x[s].device),sid)
    ei,ew,_=graphs[t]
    logits,_,_=model(x[t],ei,ew,edge_label_index=pairs.T.contiguous())
    # Drop mutable author memory to avoid leaking across separate evaluations.
    model.state_memory.clear()
    return logits


def sanitize_report_metrics(data):
    """Represent undefined evaluation metrics as JSON null, not zero or NaN.

    Fails on non-finite core metrics and any numeric fields outside the
    evaluation payload. This preserves the meaning of undefined per-class
    recalls/AUROC while catching unstable training or broken overall AP.
    """
    undefined = []
    def walk(value, path):
        if isinstance(value, dict):
            return {key: walk(v, f'{path}.{key}' if path else str(key))
                    for key, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [walk(v, f'{path}[{i}]') for i, v in enumerate(value)]
        if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
            if path.startswith('steps[') or path.startswith('summary.'):
                if path.endswith('.AP'):
                    # A missing positive class makes per-step AP undefined;
                    # otherwise a non-finite AP indicates broken predictions.
                    idx = int(path.split('[', 1)[1].split(']', 1)[0])
                    if int(data['steps'][idx]['positives']) != 0:
                        raise ValueError(f'Non-finite AP despite positives: {path}')
                if path == 'summary.mean_AP':
                    raise ValueError('Undefined overall test AP; cannot mark result complete')
                undefined.append(path)
                return None
            raise ValueError(f'Non-finite non-evaluation value at {path}: {value!r}')
        return value
    result=walk(data, '')
    if undefined:
        result['undefined_metric_paths']=undefined
    return result


def restore_cuda_rng_states(saved_states):
    """Restore saved CUDA RNG bytes after torch.load(map_location='cuda').

    Loading a checkpoint directly onto CUDA also moves stored CPU RNG tensors
    to CUDA. PyTorch's RNG setter requires CPU uint8 tensors. Moving the
    original byte values back to CPU retains deterministic continuation.
    """
    if not isinstance(saved_states, (list, tuple)) or not saved_states:
        raise TypeError('Expected a nonempty list of saved CUDA RNG states')
    states=[]
    for i,state in enumerate(saved_states):
        if not isinstance(state,torch.Tensor) or state.dtype!=torch.uint8 or state.ndim!=1:
            raise TypeError(f'Invalid CUDA RNG state {i}: expected 1D torch.ByteTensor')
        states.append(state.detach().to(device='cpu').contiguous())
    if len(states)!=torch.cuda.device_count():
        raise RuntimeError(f'CUDA GPU count changed: saved {len(states)}, visible {torch.cuda.device_count()}')
    torch.cuda.set_rng_state_all(states)


def json_atomic(path,data):
    clean=sanitize_report_metrics(data)
    if clean.get('undefined_metric_paths'):
        print('Undefined SM-TGNN metrics stored as null:',
              ', '.join(clean['undefined_metric_paths']), flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.tmp_',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(clean,f,indent=2,allow_nan=False)
            f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def torch_atomic(path,state):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.tmp_',suffix='.pt',dir=path.parent)
    os.close(fd)
    try:
        torch.save(state,temp);os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def evaluate(model,x,graphs,candidates,source_times,device):
    model.eval()
    scores={}
    with torch.no_grad():
        for t in source_times:
            c=candidates[t]
            pairs=torch.tensor(c.pairs,dtype=torch.long,device=device)
            scores[t]=torch.sigmoid(predict_logits(model,x,graphs,t,pairs)).cpu().numpy()
    return scores


def run(a):
    root = Path(a.processed_root.format(network=a.network)) if '{network}' in a.processed_root else Path(f'{a.processed_root}_{a.network}')
    d=load_data(root/f'{a.dataset}.npz')
    if d.protocol_id!=PROTOCOL_ID or d.network_mode!=a.network or d.steps!=36:
        raise RuntimeError('Wrong or incompatible prepared dataset')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
    device=torch.device(a.device)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    AuthorClass,provenance=load_author_model_class(Path(a.author_zip))
    x=torch.tensor(features_for_protocol(d,'history_phase',history=12,train_end=TRAIN_END),device=device,dtype=torch.float32)
    graphs=build_observed(d,device)
    train={t:build(d,t,universe='static_all',cap=a.train_candidate_cap) for t in TRAIN_SOURCES}
    val={t:build(d,t,universe='static_all') for t in VAL_SOURCES}
    test={t:build(d,t,universe='static_all') for t in TEST_SOURCES}
    model=AuthorClass(input_dim=x.shape[-1],num_gnn_layers=2,hidden_dim=a.hidden,state_dim=a.state_dim,
                      max_states=12).to(device)
    optim=torch.optim.Adam(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    output=Path(a.results_root)/a.network/'static_all'/a.dataset/'SMTGNN'/f'seed{a.seed}'
    output.mkdir(parents=True,exist_ok=True)
    params={'source_sha256':d.source_hash,'network_mode':a.network,'protocol_id':PROTOCOL_ID,
            'author_models_sha256':provenance['models_sha256'],'hidden':a.hidden,'state_dim':a.state_dim,
            'epochs':a.epochs,'patience':a.patience,'lr':a.lr,'weight_decay':a.weight_decay,
            'train_candidate_cap':a.train_candidate_cap,'implementation':VERSION,
            'memory_policy':'reconstruct_from_observed_input_graphs_through_source_t',
            'architecture':'author_TGNNMEM_unmodified_class','feature_mode':'history_phase'}
    final=output/'result.json';bestfile=output/'best.pt';lastfile=output/'last.pt'
    if final.exists():
        prior=json.loads(final.read_text())
        if prior.get('config')!=params or prior.get('seed')!=a.seed or prior.get('model')!='SMTGNN':
            raise RuntimeError('Existing result has incompatible provenance; refusing overwrite')
        print('Already complete:',final,flush=True);return
    best_ap=-float('inf');best_epoch=-1;bad=0;start=0
    if lastfile.exists():
        prev=torch.load(lastfile,map_location=device,weights_only=False)
        if prev.get('config')!=params:raise RuntimeError('Incompatible restart checkpoint')
        model.load_state_dict(prev['model_state']);optim.load_state_dict(prev['optimizer_state'])
        best_ap=float(prev['best_val_AP']);best_epoch=prev['best_epoch'];bad=prev['bad'];start=prev['epoch']+1
        torch.set_rng_state(prev['rng_cpu'].cpu())
        if device.type=='cuda' and prev['rng_cuda']:restore_cuda_rng_states(prev['rng_cuda'])
    hist=output/'history.csv'
    if not hist.exists():hist.write_text('epoch,train_loss,validation_AP,best_validation_AP\n')
    for epoch in range(start,a.epochs):
        if bad>=a.patience:break
        model.train();losses=[]
        order=list(TRAIN_SOURCES);random.shuffle(order)
        for t in order:
            c=train[t]
            if len(set(c.labels.tolist()))!=2:continue
            optim.zero_grad(set_to_none=True)
            pairs=torch.tensor(c.pairs,device=device,dtype=torch.long)
            labels=torch.tensor(c.labels,device=device,dtype=torch.float32)
            logits=predict_logits(model,x,graphs,t,pairs)
            loss=F.binary_cross_entropy_with_logits(logits,labels)
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite SM-TGNN loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optim.step();losses.append(float(loss.detach()))
        scores=evaluate(model,x,graphs,val,VAL_SOURCES,device)
        aps=[average_precision(val[t].labels,scores[t]) for t in VAL_SOURCES]
        val_ap=float(np.nanmean(aps))
        if val_ap>best_ap+1e-6:
            best_ap=val_ap;best_epoch=epoch;bad=0
            torch_atomic(bestfile,{'model_state':model.state_dict(),'config':params,'epoch':epoch,'val_AP':best_ap})
        else:bad+=1
        with hist.open('a') as f:f.write(f'{epoch},{np.mean(losses) if losses else float("nan"):.7f},{val_ap:.7f},{best_ap:.7f}\n')
        torch_atomic(lastfile,{'model_state':model.state_dict(),'optimizer_state':optim.state_dict(),
           'config':params,'epoch':epoch,'best_val_AP':best_ap,'best_epoch':best_epoch,'bad':bad,
           'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all() if device.type=='cuda' else None})
        print(f'{a.dataset} {a.network} seed{a.seed} epoch{epoch} val_AP={val_ap:.5f} best={best_ap:.5f}',flush=True)
    if not bestfile.exists():raise RuntimeError('No valid checkpoint produced')
    best=torch.load(bestfile,map_location=device,weights_only=False)
    model.load_state_dict(best['model_state']);model.eval()
    val_probs=evaluate(model,x,graphs,val,VAL_SOURCES,device)
    threshold=select_threshold([val[t].labels for t in VAL_SOURCES],[val_probs[t] for t in VAL_SOURCES])
    test_probs=evaluate(model,x,graphs,test,TEST_SOURCES,device)
    steps=[summarize_step(t,test[t],test_probs[t],threshold) for t in TEST_SOURCES]
    summary=aggregate_steps(steps)
    result={'dataset':d.name,'model':'SMTGNN','seed':a.seed,'source_sha256':d.source_hash,
            'network_mode':a.network,'implementation':VERSION,'input_ablation':'full',
            'model_backend':{'backend':'author_matched_adapter','model_source':'Dileo-Sottoriva/TGNNMEM',**provenance},
            'config':params,'best_epoch':best_epoch,'best_validation_AP':best_ap,'threshold':threshold,
            'protocol':{'id':PROTOCOL_ID,'train_target_t':[3,11], 'validation_target_t':[12,23],
                        'test_target_t':[24,35],'normalization_t':[0,TRAIN_END],
                        'candidate_rule':'static_all','test_mode':'rolling_one_step_ahead'},
            'device':str(device),'timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'steps':steps,'summary':summary}
    json_atomic(final,result)
    print('COMPLETE author_matched_adapter/SMTGNN',a.network,a.dataset,a.seed,
          'mean AP:',summary['mean_AP'],flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--author-zip',default=str(Path.home()/'tgl-ppi-4886.zip'))
    p.add_argument('--processed-root',default='data/processed_cycle_holdout')
    p.add_argument('--results-root',default='results_smtgnn_matched')
    p.add_argument('--network',required=True,choices=['original','causal','hybrid'])
    p.add_argument('--dataset',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--hidden',type=int,default=64)
    p.add_argument('--state-dim',type=int,default=32)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--weight-decay',type=float,default=.0005)
    p.add_argument('--train-candidate-cap',type=int,default=4096)
    return p
if __name__=='__main__':run(parser().parse_args())
