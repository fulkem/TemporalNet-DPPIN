#!/usr/bin/env python3
"""Create only the missing original-manuscript composite model configurations.

GCN-GRU/GAT-GRU are composite reference-layer baselines, not original-author
end-to-end models. Their PyG layer equivalence tests are optional and fail
closed here if the library is unavailable.
"""
import argparse,json
from pathlib import Path
from dppin.cli import manifest
from dppin.data import NAMES
from dppin.protocol import PROTOCOL_ID


def plan(path,models=('GCNGRU','GATGRU'),seeds=(42,43,44)):
    if set(models)!={'GCNGRU','GATGRU'}:raise ValueError('Only the missing two composite models belong in this manifest')
    n=manifest(path,NAMES,models,seeds,('original','causal','hybrid'))
    if n!=216:raise AssertionError(n)
    return n


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='configs/composite_models_manifest.csv')
    p.add_argument('--verify-pyg',action='store_true',help='Run current PyG GCN/GAT equality tests; failures block plan')
    args=p.parse_args(argv)
    if args.verify_pyg:
        import subprocess,sys
        import torch_geometric.nn  # fail closed: do not count skipped parity as passed
        # These tests compare the numerical PyG outputs under copied weights.
        subprocess.run([sys.executable,'-m','pytest','tests/test_v31_checks.py','-q','-k','pyg'],check=True)
    n=plan(args.output)
    print(json.dumps(dict(planned=n,protocol=PROTOCOL_ID,models=['GCNGRU','GATGRU'],
          backend='independent',notice='Custom composites of literature GCN/GAT and GRU; not certified original standalone algorithms')))

if __name__=='__main__':main()
