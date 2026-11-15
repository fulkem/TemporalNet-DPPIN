#!/usr/bin/env python3
"""Require independent, sourced metabolic phase labels; DO NOT infer them from t%12.

File schema: snapshot_t,phase_label,reference,measurement_type
36 rows, t=0..35. reference must be a meaningful citation / accession.
The independent phase labels are diagnostic only; they never enter model inputs.
"""
import argparse,csv,json
from pathlib import Path
from collections import Counter
from dppin.protocol import PROTOCOL_ID


def load_annotations(path):
    with open(path,newline='') as f:
        r=csv.DictReader(f)
        required={'snapshot_t','phase_label','reference','measurement_type'}
        if not required<=set(r.fieldnames or []):raise ValueError(f'Missing required columns {required}')
        entries=list(r)
    if len(entries)!=36:raise ValueError('Need independently annotated phase for exactly 36 snapshots')
    times=[int(r['snapshot_t']) for r in entries]
    if sorted(times)!=list(range(36)):raise ValueError('Timestamps must be exactly 0..35, no duplicates')
    for r in entries:
        if not all(r[k].strip() for k in ('phase_label','reference','measurement_type')):
            raise ValueError('Missing independent phase provenance or label')
        if r['phase_label'].strip().lower() in ('phase'+str(int(r['snapshot_t'])%12),str(int(r['snapshot_t'])%12)):
            raise ValueError('A t modulo 12 number is not independent metabolic phase evidence')
    return sorted(entries,key=lambda x:int(x['snapshot_t']))


def run(labels,diagnostics,out,model_transitions=None):
    phase=load_annotations(labels)
    by_t={int(x['snapshot_t']):x for x in phase}
    joined=[]
    with open(diagnostics,newline='') as f:
        for r in csv.DictReader(f):
            t=int(r['t'])
            x=by_t[t]
            joined.append(dict(**r,independent_metabolic_phase=x['phase_label'],
                annotation_reference=x['reference'],annotation_measurement_type=x['measurement_type']))
    if not joined:raise ValueError('No diagnostic rows')
    dest=Path(out);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(joined[0]));w.writeheader();w.writerows(joined)
    if model_transitions:
        modelrows=[]
        with open(model_transitions,newline='') as f:
            rd=csv.DictReader(f)
            if 'target_t' not in (rd.fieldnames or []):raise ValueError('Model transitions require target_t')
            for r in rd:
                t=int(r['target_t']);a=by_t[t]
                modelrows.append(dict(**r,independent_metabolic_phase=a['phase_label'],
                    annotation_reference=a['reference'],annotation_measurement_type=a['measurement_type']))
        if not modelrows:raise ValueError('No model transition rows')
        with (dest.parent/'models_with_independent_phase.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(modelrows[0]));w.writeheader();w.writerows(modelrows)
    (dest.with_suffix('.provenance.json')).write_text(json.dumps(dict(protocol=PROTOCOL_ID,
        distinction='External biological phase annotations, not t modulo 12',
        source=str(labels),n_graph_records=len(joined),label_counts=dict(Counter(x['phase_label'] for x in phase))),indent=2))
    return joined

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase-annotations',required=True)
    p.add_argument('--diagnostics',default='results_publication/biology/cycle_transition_diagnostics.csv')
    p.add_argument('--output',default='results_publication/biology/independently_aligned_phase.csv')
    p.add_argument('--model-transitions',help='Optional transition_models.csv: generates models_with_independent_phase.csv')
    a=p.parse_args();print(len(run(a.phase_annotations,a.diagnostics,a.output,a.model_transitions)),'rows joined to externally supplied phase labels')
