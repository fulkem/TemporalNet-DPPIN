#!/usr/bin/env python3
"""LEGACY utility: recreate earlier *types* of manuscript tables.

This is not the final eight-architecture paper aggregator; use
scripts/reproduce_final_release.sh for the verified manuscript tables.

Do not use its partial historical summaries as manuscript results. The source data here are the
cycle-held-out result JSONs; optional --allow-partial is for diagnostic use.
Outputs per construction keep noncomparable target definitions separate.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from dppin.data import NAMES
from dppin.models import MODEL_NAMES
from dppin.protocol import PROTOCOL_ID, TEST_SOURCES


def mean(values):
    values=np.asarray(list(values),dtype=float)
    valid=values[np.isfinite(values)]
    return float(valid.mean()) if len(valid) else float('nan')


def write_csv(path, rows):
    if not rows: raise ValueError(f'No rows for {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def gather(root, net, universe):
    files=list((Path(root)/net/universe).glob('*/*/*/result.json'))
    records=[]
    for path in files:
        r=json.loads(path.read_text())
        if r.get('protocol',{}).get('id')!=PROTOCOL_ID:
            raise ValueError(f'Wrong protocol in {path}')
        if r.get('network_mode')!=net:
            raise ValueError(f'Wrong network in {path}')
        if r.get('universe',r.get('config',{}).get('universe'))!=universe:
            raise ValueError(f'Wrong candidate universe in {path}')
        records.append(r)
    return records


def make_tables(root='results_cycle_holdout', output='results_cycle_holdout/manuscript',
                net='causal',universe='static_all',allow_partial=False):
    recs=gather(root,net,universe)
    neural=[r for r in recs if r.get('seed') is not None]
    expected={(d,m,s) for d in NAMES for m in MODEL_NAMES for s in (42,43,44)}
    observed={(r['dataset'],r['model'],int(r['seed'])) for r in neural}
    if len(observed)!=len(neural):raise ValueError('Duplicate neural result IDs detected')
    if not allow_partial and observed!=expected:
        missing=sorted(expected-observed)
        raise ValueError(f'Incomplete neural sweep: {len(missing)} missing, {len(observed-expected)} extra; e.g. {missing[:2]}')
    by_model=defaultdict(list)
    for r in neural:by_model[r['model']].append(r)

    # Table 1: one evaluation candidate set per dataset/time (not one per model).
    source_steps={}
    for r in recs:
        for s in r['steps']:
            k=(r['dataset'],int(s['source_t']))
            if k not in source_steps:source_steps[k]=s
            else:
                prior=source_steps[k]
                for field in ('n_candidates','positives','negatives','prevalence'):
                    if not np.isclose(float(s[field]),float(prior[field])):
                        raise ValueError(f'Candidate inconsistency across models for {k}/{field}')
    dist=[]
    for t in TEST_SOURCES:
        chunk=[s for (d,x),s in source_steps.items() if x==t]
        if not allow_partial and len(chunk)!=len(NAMES):raise ValueError(f'Missing candidate info at t={t}')
        row={'source_t':t,'target_t':t+1,'datasets':len(chunk)}
        for key in ('positives','negatives','n_candidates','prevalence','coverage'):
            vals=np.array([float(s[key]) for s in chunk],dtype=float)
            row.update({f'{key}_mean':mean(vals),f'{key}_min':float(np.nanmin(vals)),f'{key}_max':float(np.nanmax(vals))})
        dist.append(row)

    # Table 2: per-dataset seed means, then macro across 12 datasets.
    model_rows=[]; winner_by_dataset=defaultdict(dict)
    for model,rs in sorted(by_model.items()):
        ds=defaultdict(list)
        for r in rs:ds[r['dataset']].append(r)
        metrics=['mean_AP','mean_random_AP','mean_F1','mean_MCC','mean_AUROC']
        dr={d:{metric:mean(r['summary'][metric] for r in v) for metric in metrics} for d,v in ds.items()}
        for d,vals in dr.items():winner_by_dataset[d][model]=vals
        if not dr:continue
        row={'model':model,'datasets':len(ds),'seeds_min':min(len(v) for v in ds.values())}
        for m in metrics:row[m]=mean(v[m] for v in dr.values())
        row['AP_lift']=row['mean_AP']/row['mean_random_AP'] if row['mean_random_AP']>0 else float('nan')
        row['sd_across_datasets_AP']=float(np.std([v['mean_AP'] for v in dr.values()],ddof=1)) if len(dr)>1 else float('nan')
        model_rows.append(row)
    model_rows.sort(key=lambda a:a['mean_AP'],reverse=True)

    best=[]
    for d,m in sorted(winner_by_dataset.items()):
        name,maxrow=max(m.items(),key=lambda kv:kv[1]['mean_AP'])
        best.append({'dataset':d,'best_model_on_test_descriptive_only':name,
                     'AP':maxrow['mean_AP'],'F1':maxrow['mean_F1'],'MCC':maxrow['mean_MCC']})

    # Table 4: positive transition class sensitivity.
    recalls=[]
    for model,rs in sorted(by_model.items()):
        recalls.append({'model':model,'datasets':len({r['dataset'] for r in rs}),
             'recall_persistent':mean(r['summary']['mean_recall_persistent'] for r in rs),
             'recall_reappeared':mean(r['summary']['mean_recall_reappeared'] for r in rs)})

    by_t=defaultdict(list)
    for r in neural:
        for step in r['steps']:
            by_t[(r['model'],int(step['source_t']))].append((r['dataset'],int(r['seed']),float(step['AP'])))
    transitions=[]
    for (m,t),values in sorted(by_t.items()):
        by_d=defaultdict(list)
        for d,_,ap in values:by_d[d].append(ap)
        transitions.append({'model':m,'source_t':t,'target_t':t+1,'datasets':len(by_d),
                            'mean_AP':mean(mean(v) for v in by_d.values())})

    out=Path(output)/net/universe
    for name,rows in [('table1_candidate_distribution.csv',dist),('table2_model_performance.csv',model_rows),
                      ('table3_best_per_dataset_descriptive.csv',best),('table4_reappearance_recall.csv',recalls),
                      ('figure2_per_transition_AP.csv',transitions)]:
        write_csv(out/name,rows)
    (out/'NOTE.txt').write_text('CYCLE-HELD-OUT: train targets 3..11, validation 12..23, test 24..35. '
       'Original manuscript 0.642 AP is invalid and NOT reproduced. The best-on-test Table 3 '
       'is descriptive, not evidence for model selection. Do not combine original/causal/hybrid AP.\n')
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',default='results_cycle_holdout')
    p.add_argument('--output',default='results_cycle_holdout/manuscript')
    p.add_argument('--network',choices=('original','causal','hybrid'),default='causal')
    p.add_argument('--universe',choices=('static_all','historical'),default='static_all')
    p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args()
    print(make_tables(a.results,a.output,a.network,a.universe,a.allow_partial))

if __name__=='__main__':main()
