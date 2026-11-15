#!/usr/bin/env python3
"""Inspect completed DySAT/VGRNN ports; never certify official parity by inference.

Outputs a transparency table with trained modes and sources; supports optional
paper-ports historical comparison to the independent supervised adaptation.
"""
import argparse,csv,json
from pathlib import Path
from dppin.protocol import PROTOCOL_ID


def records(root):
    for f in sorted(Path(root).rglob('result.json')):
        r=json.loads(f.read_text()); model=r.get('model')
        if model not in ('DySAT','VGRNN'):continue
        if r['protocol']['id']!=PROTOCOL_ID:raise ValueError(f'Mismatched split: {f}')
        source=r.get('model_backend',{})
        yield dict(dataset=r['dataset'],construction=r['network_mode'],model=model,
                   seed=r['seed'],backend=source.get('backend','unknown'),
                   objective=('random_walk_context_and_downstream_BCE' if model=='DySAT'
                              else 'variational_reconstruction_KL_and_prior_forecast'),
                   numerical_original_author_parity='NOT_ESTABLISHED',
                   source_revision=source.get('revision',''),
                   best_validation_ap=r.get('best_validation_AP'),
                   test_ap=r['summary']['mean_AP'],
                   best_epoch=r.get('best_epoch'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',default='results_paper_ports')
    ap.add_argument('--output',default='results_publication/paper_objective_provenance.csv')
    a=ap.parse_args();rows=list(records(a.results))
    if len(rows)!=216:raise RuntimeError(f'Expected 216 complete paper-objective port results, found {len(rows)}')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(f'{len(rows)} port results audited; numerical original-author equivalence remains unverified')

if __name__=='__main__':main()
