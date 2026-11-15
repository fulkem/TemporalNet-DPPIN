#!/usr/bin/env python3
"""Validate and summarize 7-model edge-level checkpoint replay exports.

No training, no new test-time prediction. Distinguishes inferred graph events
from physical PPIs. Optional curated GO map is never downloaded automatically.
"""
from __future__ import annotations
import argparse,csv,gzip,json,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dppin.data import NAMES
from dppin.protocol import PROTOCOL_ID
from scripts.publication.export_all_model_edges import MODELS,NETS

SEEDS=(42,43,44)

def save(path,rows):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def bh(p):
    order=np.argsort(p);q=np.ones(len(p));current=1.
    for k in range(len(p)-1,-1,-1):
        j=order[k];current=min(current,float(p[j])*len(p)/(k+1));q[j]=current
    return q

def enrichment(genedata,go_path,permutations=1999):
    gene_to_go=defaultdict(set)
    with open(go_path,newline='') as f:
        rd=csv.DictReader(f)
        if not {'gene','go_id'}<=set(rd.fieldnames or []):raise ValueError('Curated map requires gene,go_id')
        for r in rd:
            if r['gene'] and r['go_id']:gene_to_go[r['gene']].add(r['go_id'])
    groups=defaultdict(list)
    for r in genedata:groups[(r['network'],r['dataset'],r['model'])].append(r)
    out=[]
    for (net,ds,model),rows in groups.items():
        mapped=[r for r in rows if r['gene'] in gene_to_go]
        coverage=len(mapped)/max(1,len(rows))
        if coverage<.60:
            raise ValueError(f'GO coverage {coverage:.1%} for {net}/{ds}/{model}; verify identifiers before interpreting')
        vals=np.asarray([float(r['excess_disappearing_FP_per_degree']) for r in mapped]);
        deg=np.asarray([max(0,int(r['static_degree'])) for r in mapped])
        bounds=np.unique(np.quantile(np.log1p(deg),np.linspace(.1,.9,9)))
        buckets=np.digitize(np.log1p(deg),bounds)
        terms=defaultdict(list)
        for j,r in enumerate(mapped):
            for go in gene_to_go[r['gene']]:terms[go].append(j)
        terms={term:np.asarray(idx,dtype=int) for term,idx in terms.items() if 5<=len(idx)<=len(mapped)//2}
        if not terms:continue
        obs={term:float(vals[idx].mean()) for term,idx in terms.items()}
        count=Counter();rng=np.random.default_rng(2026)
        for _ in range(permutations):
            shuffled=vals.copy()
            for b in np.unique(buckets):
                k=np.flatnonzero(buckets==b)
                if len(k)>1:shuffled[k]=rng.permutation(vals[k])
            for term,idx in terms.items():
                if float(shuffled[idx].mean())>=obs[term]-1e-12:count[term]+=1
        block=[]
        for term,idx in terms.items():
            block.append(dict(network=net,dataset=ds,model=model,GO_ID=term,
                        n_genes=len(idx),mapped_coverage=coverage,mean_degree_adjusted_disappearing_FP=obs[term],
                        permutation_p=(count[term]+1)/(permutations+1),permutations=permutations))
        adj=bh([x['permutation_p'] for x in block]);
        for r,q in zip(block,adj):r['BH_q_within_source']=float(q)
        out.extend(block)
    return out


def run(root,out,models=MODELS,seeds=SEEDS,partial=False,go_map=None):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    per_transition=[];incomplete=[];seen=set();gene=defaultdict(lambda:{'fp':0,'degree':0})
    edge_rows=0
    for net in NETS:
        for ds in NAMES:
            folder=root/net/ds
            for model in models:
                conditions=['full']+(['no_topology','no_edge_weight','neither'] if model in ('GCNGRU','GATGRU') else [])
                for condition in conditions:
                    for seed in seeds:
                        key=(net,ds,model,condition,seed)
                        meta=folder/f'{model}_{condition}_seed{seed}.transitions.csv'
                        edges=folder/f'{model}_{condition}_seed{seed}.edges.csv.gz'
                        if not meta.is_file() or not edges.is_file():
                            incomplete.append(dict(network=net,dataset=ds,model=model,condition=condition,seed=seed))
                            continue
                        if key in seen:raise ValueError('Duplicate replay configuration')
                        seen.add(key)
                        with meta.open() as f:rows=list(csv.DictReader(f))
                        if len(rows)!=12 or [int(x['target_t']) for x in rows]!=list(range(24,36)):
                            raise ValueError(f'Test time mismatch {meta}')
                        if any(r.get('condition')!=condition for r in rows):raise ValueError('Wrong mask metadata')
                        per_transition.extend(rows)
                        with gzip.open(edges,'rt') as f:
                            for r in csv.DictReader(f):
                                edge_rows+=1
                                if (r['network'],r['dataset'],r['model'],r['condition'],int(r['seed']))!=key:
                                    raise ValueError(f'Edge metadata mismatch {edges}')
                                if int(r['target_t'])!=32 or r['class']!='disappearing' or r['selected_topK']!='1':
                                    continue
                                for g,deg in ((r['gene_u'],r['observed_input_degree_u']),
                                              (r['gene_v'],r['observed_input_degree_v'])):
                                    entry=gene[(net,ds,model,condition,str(g))]
                                    entry['fp']+=1
                                    entry['degree']=max(entry['degree'],int(deg))
    expected=len(NETS)*len(NAMES)*len(seeds)*sum(4 if m in ('GCNGRU','GATGRU') else 1 for m in models)
    if incomplete and not partial:
        raise ValueError(f'Missing {len(incomplete)} of {expected}; first={incomplete[:3]}')
    save(out/'missing_replays.csv',incomplete)
    save(out/'all_model_edge_transition_stats.csv',per_transition)
    classes=[]
    for r in per_transition:
        counts=json.loads(r['edge_class_counts'])
        for name,val in counts.items():
            is_positive=name in ('persistent','reappearing','first_appearance')
            classes.append(dict(network=r['network'],dataset=r['dataset'],model=r['model'],condition=r['condition'],
                seed=r['seed'],target_t=r['target_t'],phase=r['phase'],edge_class=name,
                label_positive=is_positive,eligible_pairs=val['total'],selected_topK=val['selected'],
                selection_fraction=val['selected']/val['total'] if val['total'] else ''))
    save(out/'edge_class_metrics.csv',classes)
    geneout=[]
    for (net,ds,model,condition,g),v in sorted(gene.items()):
        geneout.append(dict(network=net,dataset=ds,model=model,condition=condition,
           target_t=32,gene=g,phase8_disappearing_FP_atK=v['fp'],
           observed_input_degree_at_31=v['degree'],
           error_frequency_per_observed_neighbor=v['fp']/max(1,v['degree']),
           note='Repeated across seeds; not a causal gene attribution'))
    save(out/'phase8_error_genes.csv',geneout)
    ref={(r['network'],r['dataset'],r['model'],r['seed'],r['target_t'],r['condition']):r for r in per_transition}
    matched=[]
    for r in per_transition:
        if r['model'] not in ('GCNGRU','GATGRU') or r['condition']=='full':continue
        full=ref.get((r['network'],r['dataset'],r['model'],r['seed'],r['target_t'],'full'))
        if not full:raise ValueError('Missing paired full model')
        matched.append(dict(network=r['network'],dataset=r['dataset'],model=r['model'],condition=r['condition'],
            seed=r['seed'],target_t=r['target_t'],phase=r['phase'],
            full_minus_masked_AP=float(full['AP'])-float(r['AP']),
            extra_disappearing_FP_full=int(full['disappearing_FP_at_K'])-int(r['disappearing_FP_at_K']),
            extra_total_FP_full=int(full['false_positives_at_K'])-int(r['false_positives_at_K']),
            full_precision_at_K=float(full['precision_at_K']),masked_precision_at_K=float(r['precision_at_K'])))
    save(out/'paired_edge_error_contrasts.csv',matched)
    if go_map:
        raise ValueError('GO analysis requires a full static-PPI protein background; selected-edge export alone is insufficient. '+
                         'Keep GO analysis as pending until the background is joined and validated.')
    status=dict(expected_runs=expected,replayed_runs=len(seen),missing_runs=len(incomplete),
        per_transition_records=len(per_transition),edge_records=edge_rows,
        paired_control_transition_records=len(matched),
        protocol=PROTOCOL_ID,GO_enrichment='Not run: annotation+degree-matched background pending')
    (out/'status.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2))
    return status

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--input',default='results_publication/all_model_edges')
    a.add_argument('--out',default='results_publication/all_model_edge_analysis')
    a.add_argument('--allow-partial',action='store_true')
    opts=a.parse_args();run(opts.input,opts.out,partial=opts.allow_partial)
