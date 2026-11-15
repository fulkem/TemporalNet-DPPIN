#!/usr/bin/env python3
"""Source-dependent numerical model parity gates; no training or Slurm jobs.

Runs only when the official IBM source/PyG Temporal are installed. A missing
reference is a FAILURE, never a skipped/passed parity check.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from dppin.models import Graph, EvolveGCN, GConvGRU
from dppin.reference_backends import AuthorEvolveGCN, AuthorGConvGRU, author_provenance


def _pairs():
    return [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,0],[0,4],[2,6]]


def _copy_evolve_weights(independent, original, kind):
    with torch.no_grad():
        for ours, source in zip((independent.layer1, independent.layer2),
                                (original.layer1, original.layer2)):
            source.GCN_init_weights.copy_(ours.W0)
            refcell=source.evolve_weights
            for n, src in [('update','update'),('reset','reset'),('candidate','htilda')]:
                a=getattr(ours.cell,n); b=getattr(refcell,src)
                b.W.copy_(a.W); b.U.copy_(a.U); b.bias.copy_(a.bias)
            if kind == 'H':
                refcell.choose_topk.original.scorer.copy_(ours.pool.scorer)


def test_evolve(kind, tol):
    torch.manual_seed(123)
    own = EvolveGCN(5,4,kind)
    source = AuthorEvolveGCN(5,4,kind)
    _copy_evolve_weights(own,source,kind)
    graphs=[Graph(_pairs(),8,'cpu') for _ in range(3)]
    x=torch.randn(36,8,5)
    t=[2,3,4]
    a,_=own(graphs,x,t)
    b,_=source(graphs,x,t)
    delta=(a-b).abs().max().item()
    own.zero_grad(set_to_none=True); source.zero_grad(set_to_none=True)
    a.square().sum().backward();b.square().sum().backward()
    grad_delta=(own.layer1.W0.grad-source.layer1.GCN_init_weights.grad).abs().max().item()
    return {'name':'EvolveGCN'+kind,'output_max_abs_error':delta,
            'initial_weight_gradient_max_abs_error':grad_delta,
            'source':author_provenance('EvolveGCN'+kind),
            'passed':delta<=tol and grad_delta<=tol}


def test_gconvgru(tol):
    torch.manual_seed(321)
    own = GConvGRU(5,4,K=2)
    ref = AuthorGConvGRU(5,4,K=2)
    gates=[('zx','conv_x_z'),('zh','conv_h_z'),('rx','conv_x_r'),('rh','conv_h_r'),
           ('hx','conv_x_h'),('hh','conv_h_h')]
    with torch.no_grad():
        for ours_name,ref_name in gates:
            a=getattr(own,ours_name);b=getattr(ref.cell,ref_name)
            for ours_layer,ref_layer in zip(a.linears,b.lins):
                ref_layer.weight.copy_(ours_layer.weight)
            b.bias.copy_(a.bias)
    graph=Graph(_pairs(),8,'cpu')
    x=torch.randn(36,8,5)
    ours,_=own([graph],x,[2]); author,_=ref([graph],x,[2])
    delta=(ours-author).abs().max().item()
    own.zero_grad(set_to_none=True);ref.zero_grad(set_to_none=True)
    ours.square().sum().backward();author.square().sum().backward()
    grad=(own.zx.linears[0].weight.grad-ref.cell.conv_x_z.lins[0].weight.grad).abs().max().item()
    return {'name':'GConvGRU','output_max_abs_error':delta,
            'initial_weight_gradient_max_abs_error':grad,
            'source':author_provenance('GConvGRU'),
            'passed':delta<=tol and grad<=tol}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',default=['EvolveGCNH','EvolveGCNO','GConvGRU'],
                   choices=['EvolveGCNH','EvolveGCNO','GConvGRU'])
    p.add_argument('--tolerance',type=float,default=1e-5)
    p.add_argument('--out',default='references/parity_report.json')
    a=p.parse_args()
    torch.set_num_threads(1)
    result=[]
    for model in a.models:
        try:
            test=(test_evolve(model[-1],a.tolerance) if model.startswith('EvolveGCN')
                  else test_gconvgru(a.tolerance))
        except Exception as exc:
            test={'name':model,'passed':False,'error':f'{type(exc).__name__}: {exc}'}
        result.append(test)
        print(json.dumps(test),flush=True)
    target=ROOT/a.out
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps({'tolerance':a.tolerance,'checks':result},indent=2)+'\n')
    print('Saved:',target)
    return 0 if result and all(r['passed'] for r in result) else 1

if __name__=='__main__':
    raise SystemExit(main())
