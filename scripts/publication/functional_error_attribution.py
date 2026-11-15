#!/usr/bin/env python3
"""Degree-matched GO enrichment of excess false positives from already saved checkpoints.

NO model training. Uses the independent full/no_topology model edge replay files
from scripts/publication/export_all_model_edges.py. Requires curated SGD GAF and
verifies exact static-PPI protein background, all seeds, and phase/target alignment.
Results are associations of inferred expression-derived edges, not binding claims.
"""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from dppin.data import load,NAMES
from dppin.protocol import PROTOCOL_ID

NETWORKS=('original','causal','hybrid')
MODELS=('GCNGRU','GATGRU')
SEEDS=(42,43,44)


def go_annotations(gaf):
    """Return GO IDs by genuine SGD identifiers; no guesswork or names inferred."""
    path=Path(gaf)
    op=gzip.open if path.suffix=='.gz' else open
    mapping=defaultdict(set)
    with op(path,'rt',encoding='utf-8') as handle:
        for line in handle:
            if not line.strip() or line.startswith('!'):continue
            fields=line.rstrip('\n').split('\t')
            if len(fields)<15:raise ValueError('Invalid GAF 2.x line')
            if fields[0]!='SGD':continue
            if 'NOT' in fields[3].split('|'):continue
            if fields[6] in ('IEA','ND'):continue  # curated, evidence-backed annotations
            if fields[8]!='P':continue             # biological process ontology only
            ids=set((fields[1],fields[2],*fields[10].split('|')))
            for identifier in ids:
                if identifier.strip():mapping[identifier.strip().upper()].add(fields[4])
    if not mapping:raise ValueError('No SGD biological-process annotations passed filters')
    return mapping


def static_degrees(d):
    deg=np.zeros(d.n,dtype=np.int64)
    for k in d.static_keys:
        u,v=divmod(int(k),d.n);deg[u]+=1;deg[v]+=1
    return deg


def selected_disappearing_gens(path,target=32):
    """Read SELECTED disappearing false positives. Records not exported are unselected.

    The exporter includes all selected Top-K pairs even without --all-pairs, so
    this calculation is exact for selected false positives.
    """
    names=defaultdict(int)
    with gzip.open(path,'rt',newline='') as f:
        rd=csv.DictReader(f)
        required={'target_t','class','label','selected_topK','gene_u','gene_v'}
        if not required<=set(rd.fieldnames or []):raise ValueError('Incompatible replay CSV')
        for r in rd:
            if int(r['target_t'])!=target:continue
            if r['class']=='disappearing' and int(r['label'])==0 and int(r['selected_topK'])==1:
                names[r['gene_u'].upper()]+=1;names[r['gene_v'].upper()]+=1
    return names


def bh(p):
    p=np.asarray(p,dtype=np.float64)
    idx=np.argsort(p);out=np.ones(len(p));best=1.
    for j in range(len(p)-1,-1,-1):
        i=idx[j];best=min(best,float(p[i])*len(p)/(j+1));out[i]=best
    return out


def score_pair(genes,degree,root,network,dataset,model,target=32,seeds=SEEDS):
    """Paired full-minus-masked disappearing FP counts by node, per seed averaged."""
    diff=np.zeros(len(genes),dtype=float)
    raw_full=np.zeros(len(genes),dtype=float)
    raw_masked=np.zeros(len(genes),dtype=float)
    for seed in seeds:
        runbase=Path(root)/network/dataset
        prefix=f'{model}_{{}}_seed{seed}.edges.csv.gz'
        a=runbase/prefix.format('full');b=runbase/prefix.format('no_topology')
        if not a.exists() or not b.exists():
            raise FileNotFoundError(f'Matched replay missing: {a} or {b}')
        full=selected_disappearing_gens(a,target)
        mask=selected_disappearing_gens(b,target)
        for i,g in enumerate(genes):
            g=g.upper();raw_full[i]+=full.get(g,0);raw_masked[i]+=mask.get(g,0)
    raw_full/=len(seeds);raw_masked/=len(seeds)
    diff=raw_full-raw_masked
    return diff,raw_full,raw_masked


def degree_permutation_enrichment(genes,degree,delta,annotations,*,nperm=999,seed=2026,
                                  min_coverage=.60,min_term=5,max_fraction=.60):
    """One-sided positive excess FP enrichment using fixed curated gene-to-GO mapping.

    Shuffle DEGREE-NORMALIZED per-gene signed error scores within quantile degree
    strata of eligible, annotated static-network protein background.
    """
    genes=np.asarray(genes,dtype=str);degree=np.asarray(degree)
    if len(genes)!=len(degree) or len(genes)!=len(delta):raise ValueError('Mismatched background arrays')
    eligible=np.flatnonzero(degree>0)
    mapped=np.asarray([i for i in eligible if genes[i].upper() in annotations],dtype=np.int64)
    coverage=len(mapped)/max(1,len(eligible))
    if coverage<min_coverage:raise ValueError(f'GO mapping coverage {coverage:.1%}, need {min_coverage:.0%}; inspect identifiers')
    if len(mapped)<2*min_term:raise ValueError('Too few mapped static-background genes')
    local_genes=genes[mapped]
    deg=degree[mapped].astype(float)
    # Every selected false-positive edge has two endpoints, so per-gene counts
    # are normalized to the *static-PPI* number of eligible opportunities.
    score=np.asarray(delta,dtype=float)[mapped]/np.maximum(1,deg)
    boundaries=np.unique(np.quantile(np.log1p(deg),[.2,.4,.6,.8]))
    bins=np.searchsorted(boundaries,np.log1p(deg),side='right')
    terms=defaultdict(list)
    for i,g in enumerate(local_genes):
        for go in annotations[g.upper()]:terms[go].append(i)
    terms={go:np.asarray(idx,dtype=np.int64) for go,idx in terms.items()
           if min_term<=len(idx)<=max_fraction*len(mapped)}
    if not terms:raise ValueError('No GO terms with sufficient background coverage')
    baseline=float(score.mean())
    observed={go:float(score[ix].mean()-baseline) for go,ix in terms.items()}
    exceed=dict.fromkeys(terms,0)
    rng=np.random.default_rng(seed)
    groups=[np.flatnonzero(bins==b) for b in np.unique(bins)]
    for _ in range(nperm):
        shuffled=score.copy()
        for ix in groups:
            if len(ix)>1:shuffled[ix]=rng.permutation(shuffled[ix])
        population=float(shuffled.mean())
        for go,ix in terms.items():
            if float(shuffled[ix].mean()-population)>=observed[go]-1e-14:
                exceed[go]+=1
    rows=[]
    for go,ix in sorted(terms.items()):
        rows.append(dict(go_id=go,n_annotated_background=len(mapped),n_static_background=len(eligible),
             mapped_fraction=coverage,n_go_genes=len(ix),
             mean_excess_fp_per_static_edge_in_term=float(score[ix].mean()),
             mean_excess_fp_per_static_edge_background=baseline,
             effect_vs_background=observed[go],
             permutation_p=(exceed[go]+1)/(nperm+1),permutations=nperm,
             enrichment_direction='positive_excess_disappearing_FP_full_vs_no_topology'))
    q=bh([r['permutation_p'] for r in rows])
    for r,val in zip(rows,q):r['BH_q_within_dataset_model']=float(val)
    return rows,coverage


def write_csv(path,records):
    records=list(records);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not records:raise ValueError('No rows to write')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def run(root,replays,gaf,out,networks=('causal',),models=MODELS,target=32,nperm=999):
    root,replays,out=map(Path,(root,replays,out))
    mapping=go_annotations(gaf)
    results=[];proteins=[];summary=[]
    for network in networks:
        for name in NAMES:
            data=load(root/f'data/processed_cycle_holdout_{network}/{name}.npz')
            if data.protocol_id!=PROTOCOL_ID:raise ValueError('Protocol mismatch')
            deg=static_degrees(data)
            genes=[str(g).upper() for g in data.names]
            if len(set(genes))!=len(genes):raise ValueError('Ambiguous duplicate gene IDs')
            for model in models:
                delta,full,masked=score_pair(genes,deg,replays,network,name,model,target)
                enrich,coverage=degree_permutation_enrichment(genes,deg,delta,mapping,nperm=nperm)
                for r in enrich:r.update(network=network,dataset=name,model=model,target_t=target)
                results+=enrich
                for gene,degree,df,f,m in zip(genes,deg,delta,full,masked):
                    if degree:
                        proteins.append(dict(network=network,dataset=name,model=model,target_t=target,
                           gene=gene,static_degree=int(degree),full_disappearing_FP_mean=f,
                           no_topology_disappearing_FP_mean=m,excess_full_FP_mean=df,
                           excess_FP_per_static_degree=float(df/degree)))
                summary.append(dict(network=network,dataset=name,model=model,target_t=target,
                    mapped_background_fraction=coverage,mean_extra_FP_endpoints=float(delta.sum()),
                    extra_FP_pairs=float(delta.sum()/2),GO_tests=len(enrich)))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'go_degree_matched_enrichment.csv',results)
    write_csv(out/'per_protein_error_burden.csv',proteins)
    write_csv(out/'biological_attribution_summary.csv',summary)
    sha=hashlib.sha256(Path(gaf).read_bytes()).hexdigest()
    (out/'provenance.json').write_text(json.dumps(dict(protocol=PROTOCOL_ID,
          graph_interpretation='DPPIN edges are expression-derived, not physical interaction transitions',
          goal='degree-matched annotation enrichment of full minus no_topology disappearing FP',
          test_target=target, annotation_sha256=sha,annotation_source=str(gaf),
          n_permutations=nperm,source_networks=list(networks),
          background='all protein endpoints in static-PPI eligible pairs per network, with curated GO coverage',
          independence='network sources share expression time-series; p/q descriptive and network-local',
          result_rows=len(results)),indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    p.add_argument('--edge-replays',default='results_publication/all_model_edges')
    p.add_argument('--sgd-gaf',required=True)
    p.add_argument('--out',default='results_publication/functional_attribution')
    p.add_argument('--networks',default='causal')
    p.add_argument('--target',type=int,default=32)
    p.add_argument('--permutations',type=int,default=999)
    args=p.parse_args()
    if args.target not in range(24,36):p.error('target must be in the test cycle, 24..35')
    info=run(args.root,args.edge_replays,args.sgd_gaf,args.out,
             networks=tuple(args.networks.split(',')),target=args.target,nperm=args.permutations)
    print('GO and gene error attribution:',len(info),'dataset-model groups')
