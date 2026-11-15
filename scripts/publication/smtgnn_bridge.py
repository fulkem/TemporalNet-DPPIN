#!/usr/bin/env python3
"""Reproducible *interface* to Dileo et al. SM-TGNN. NOT a SM-TGNN implementation.

Exports source/target graph data and exact static candidates; validates third-
cycle predictions from a separately installed upstream implementation. Requiring
complete predictions and author revision prevents fabricated comparisons.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from dppin.data import load
from dppin.candidates import build
from dppin.protocol import PROTOCOL_ID, TRAIN_SOURCES, VAL_SOURCES, TEST_SOURCES
from dppin.evaluation import average_precision


def export(d,out):
    if d.protocol_id!=PROTOCOL_ID:raise ValueError('Protocol mismatch')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    info=[]
    for partition,sources in [('train',TRAIN_SOURCES),('validation',VAL_SOURCES),('test',TEST_SOURCES)]:
        for t in sources:
            c=build(d,t,universe='static_all',cap=None)
            p=out/f'{partition}_t{t:02d}.npz'
            # Never put held-out test labels in the files passed to external author code.
            fields=dict(pairs=c.pairs,input_weights=c.weights,
                         static_ids=d.node_ids,expression_observed=d.expression[:t+1],
                         graph_source_u=np.array([k//d.n for k in d.inputs[t]],dtype=np.int64),
                         graph_source_v=np.array([k%d.n for k in d.inputs[t]],dtype=np.int64))
            if partition != 'test': fields['labels']=c.labels
            np.savez_compressed(p,**fields)
            info.append(dict(split=partition,source_t=t,target_t=t+1,
                             file=p.name,n_candidates=len(c.labels),positives=int(c.labels.sum()) if partition != "test" else None))
    (out/'manifest.json').write_text(json.dumps(dict(protocol=PROTOCOL_ID,dataset=d.name,
          construction=d.network_mode,source_hash=d.source_hash,
          requirement='Author code may train on train only; validation used only for selection; test predictions frozen',
          files=info),indent=2))
    return len(info)


def import_predictions(d,predictions,metadata):
    """CSV columns: source_t, candidate_index, score.

    candidate_index is the index of the stored sorted pair in that timepoint's
    test_t*.npz, *not* a raw protein identifier. Exported test files exclude test labels. Author code must supply this
    array exactly, and must not fit on test targets.
    """
    meta=json.loads(Path(metadata).read_text())
    if meta.get('implementation')!='SM-TGNN' or not meta.get('upstream_commit'):
        raise ValueError('Require real SM-TGNN implementation ID and upstream revision')
    if not meta.get('cycle1_train_only') or not meta.get('cycle2_selection_only'):
        raise ValueError('Training/selection provenance missing')
    by={t:{} for t in TEST_SOURCES}
    with open(predictions,newline='') as f:
        for r in csv.DictReader(f):
            t=int(r['source_t']);i=int(r['candidate_index']);s=float(r['score'])
            if t not in by or not np.isfinite(s) or i in by[t]:raise ValueError('Invalid/duplicate forecast')
            by[t][i]=s
    out=[]
    for t in TEST_SOURCES:
        c=build(d,t,universe='static_all',cap=None)
        if set(by[t])!=set(range(len(c.labels))):raise ValueError(f'Incomplete/misaligned t={t} candidate scores')
        scores=np.array([by[t][i] for i in range(len(c.labels))])
        out.append(dict(dataset=d.name,network=d.network_mode,source_t=t,target_t=t+1,
                   ap=average_precision(c.labels,scores),n_candidates=len(c.labels),
                   positive=int(c.labels.sum()),upstream_commit=meta['upstream_commit']))
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,help='One prepared DPPIN .npz')
    p.add_argument('--export',help='Target directory')
    p.add_argument('--predictions',help='Author implementation prediction CSV')
    p.add_argument('--provenance',help='JSON with implementation, upstream_commit, cycle1_train_only, cycle2_selection_only')
    p.add_argument('--output',default='results_publication/smtgnn_checked_scores.csv')
    args=p.parse_args(argv)
    d=load(args.data)
    if args.export:
        print('Exported',export(d,args.export),'transition files');return
    if not args.predictions or not args.provenance:raise SystemExit('Supply --export or both --predictions and --provenance')
    rows=import_predictions(d,args.predictions,args.provenance)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('Validated',len(rows),'held-out test transitions')

if __name__=='__main__':main()
