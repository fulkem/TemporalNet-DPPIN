#!/usr/bin/env python3
"""Merge only cycle-held-out results; paired summary and per-phase diagnostics.

Input roots are existing completed neural and baseline result folders. Test
scores are never used to choose hyperparameters or the reference baseline.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from dppin.protocol import PROTOCOL_ID


def gather(roots):
    out=[]; seen=set()
    for root in roots:
        for f in sorted(Path(root).rglob('result.json')):
            r=json.loads(f.read_text());proto=r.get('protocol',{})
            if proto.get('id')!=PROTOCOL_ID:raise ValueError(f'Invalid protocol: {f}')
            row=dict(network=r['network_mode'],dataset=r['dataset'],model=r['model'],
                     seed=r.get('seed'),method_source=r.get('model_backend',{}).get('backend','baseline'),
                     mean_ap=r['summary']['mean_AP'],path=str(f))
            key=(row['network'],row['dataset'],row['model'],row['seed'])
            if key in seen:raise ValueError(f'Duplicate complete run: {key}')
            seen.add(key);out.append(row)
    return out


def paired_model_summary(rows):
    x=defaultdict(list)
    for r in rows:
        if r['mean_ap'] is None:continue
        x[(r['network'],r['model'],r['dataset'])].append(float(r['mean_ap']))
    result=[]
    for net,model in sorted({(a,b) for (a,b,c) in x}):
        ds=[np.mean(v) for (a,b,c),v in x.items() if a==net and b==model]
        result.append(dict(network=net,model=model,number_datasets=len(ds),
                           macro_mean_AP=float(np.mean(ds)),
                           min_dataset_AP=float(np.min(ds)),max_dataset_AP=float(np.max(ds))))
    return result


def write(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',nargs='+',default=['results_cycle_holdout','results_reference_holdout','results_paper_ports'])
    ap.add_argument('--output',default='results_publication')
    a=ap.parse_args();rows=gather(a.results)
    output=Path(a.output)
    write(output/'combined_results.csv',rows)
    write(output/'macro_model_AP.csv',paired_model_summary(rows))
    print(json.dumps(dict(total=len(rows),models=sorted({r['model'] for r in rows})),indent=2))

if __name__=='__main__':main()
