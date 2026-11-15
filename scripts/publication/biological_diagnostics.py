#!/usr/bin/env python3
"""Cycle-specific *expression-derived* PPI diagnostics; no biological claims without annotations.

Inputs are the same processed DPPIN datasets used by the fixed cycle-1/2/3 protocol.
Outputs: (a) per-step graph turnover/density/expression autocorrelation, (b)
per-gene expression phase recurrence, (c) optional descriptive GO enrichment.
Gene names are taken verbatim from the original DPPIN features; no guessed mappings.
"""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from dppin.data import load
from dppin.protocol import PROTOCOL_ID


def phi(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.corrcoef(x[:24], x[12:])[0, 1]) if x.std() > 1e-12 else float('nan')


def step_rows(d):
    if d.protocol_id != PROTOCOL_ID: raise ValueError('Protocol mismatch')
    n = d.n; denom = max(1, len(d.static_keys))
    x = d.expression
    for t in range(36):
        a = set(d.inputs[t]); prev = set(d.inputs[t-1]) if t else set()
        phase = t % 12; cycle = 1 + t // 12
        prior_phase = set(d.inputs[t-12]) if t >= 12 else set()
        shared = len(a & prev); union = len(a | prev)
        active_nodes = set()
        for k in a: active_nodes.update((k//n,k%n))
        yield dict(dataset=d.name, construction=d.network_mode, t=t, cycle=cycle,
                   phase=phase, input_edges=len(a), static_pairs=len(d.static_keys),
                   input_density=len(a)/denom, active_proteins=len(active_nodes),
                   newly_active_edges=len(a-prev) if t else 0,
                   disappeared_edges=len(prev-a) if t else 0,
                   persistent_edges=shared if t else 0,
                   turnover_jaccard=1-shared/union if t and union else float('nan'),
                   previous_cycle_jaccard=len(a & prior_phase)/len(a | prior_phase)
                       if t >= 12 and (a or prior_phase) else float('nan'),
                   expression_mean=float(x[t].mean()),
                   expression_sd=float(x[t].std()),
                   expr_corr_previous_cycle=float(np.corrcoef(x[t],x[t-12])[0,1])
                       if t >= 12 and x[t].std()>1e-12 and x[t-12].std()>1e-12 else float('nan'))


def gene_rows(d):
    x = d.expression
    for j, gene in enumerate(d.names):
        y=x[:,j]; phased=y.reshape(3,12).mean(0)
        # These are descriptive expression features, NOT GO biological labels.
        yield dict(dataset=d.name, construction=d.network_mode,
                   gene=str(gene), node_id=int(d.node_ids[j]),
                   mean_expression=float(y.mean()), std_expression=float(y.std()),
                   same_phase_cycle12_correlation=phi(y),
                   peak_phase=int(np.argmax(phased)),
                   phase_amplitude=float(phased.max()-phased.min()))


def save_csv(path, rows):
    rows = list(rows)
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: raise ValueError('No records')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return len(rows)


def bh(p):
    p=np.asarray(p,dtype=float);out=np.zeros(len(p));best=1.
    for rank,i in reversed(list(enumerate(np.argsort(p),1))):
        best=min(best,float(p[i])*len(p)/rank);out[i]=best
    return out.tolist()


def enrich_go(gene_rows, mappings, *, quantile=.9, min_term=5):
    """Optional descriptive enrichment of high cycle-correlation genes.

    Gene-to-GO CSV must contain two columns gene,go_id from a curated external
    source; no GO labels are inferred here. Separate dataset universes.
    """
    from scipy.stats import hypergeom
    by_ds=defaultdict(list)
    for r in gene_rows: by_ds[(r['dataset'],r['construction'])].append(r)
    mapping=defaultdict(set)
    with open(mappings,newline='') as f:
        for r in csv.DictReader(f):
            mapping[r['gene']].add(r['go_id'])
    out=[]
    for (ds,net), rows in sorted(by_ds.items()):
        labeled={r['gene']:float(r['same_phase_cycle12_correlation']) for r in rows
                 if r['gene'] in mapping and np.isfinite(float(r['same_phase_cycle12_correlation']))}
        if len(labeled)<min_term: continue
        threshold=np.quantile(list(labeled.values()),quantile)
        chosen={g for g,v in labeled.items() if v>=threshold}
        by_go=defaultdict(set)
        for gene in labeled:
            for term in mapping[gene]: by_go[term].add(gene)
        block=[]
        for term,universe in by_go.items():
            if len(universe)<min_term:continue
            hit=len(chosen & universe)
            p=float(hypergeom.sf(hit-1,len(labeled),len(universe),len(chosen)))
            block.append(dict(dataset=ds,construction=net,go_id=term,
                              mapped_background_genes=len(labeled),selected_genes=len(chosen),
                              genes_in_term=len(universe),overlap=hit,hypergeometric_p=p))
        for r,q in zip(block,bh([z['hypergeometric_p'] for z in block])):
            r['BH_FDR']=q
        out.extend(block)
    return out


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--processed-root',default='data/processed_cycle_holdout')
    ap.add_argument('--output',default='results_publication/biology')
    ap.add_argument('--go-map',help='Optional curated CSV with gene,go_id columns')
    args=ap.parse_args(argv)
    root=Path(args.processed_root); data=[]
    for network in ('original','causal','hybrid'):
        files=sorted(Path(f'{root}_{network}').glob('*.npz'))
        if len(files)!=12: raise RuntimeError(f'Expected 12 datasets for {network}, found {len(files)}')
        data.extend(load(f) for f in files)
    transitions=[r for d in data for r in step_rows(d)]
    genes=[r for d in data for r in gene_rows(d)]
    dest=Path(args.output)
    counts={'transitions':save_csv(dest/'cycle_transition_diagnostics.csv',transitions),
            'genes':save_csv(dest/'gene_phase_diagnostics.csv',genes)}
    if args.go_map:
        enriched=enrich_go(genes,args.go_map)
        if enriched: counts['go_terms']=save_csv(dest/'optional_go_enrichment.csv',enriched)
    (dest/'manifest.json').write_text(json.dumps(dict(protocol=PROTOCOL_ID,counts=counts,
          caveat='Constructed expression-derived graph snapshots, NOT direct protein-binding evidence'),indent=2))
    print(json.dumps(counts))

if __name__=='__main__': main()
