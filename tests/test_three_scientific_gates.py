"""Contract tests: archival source, biological label provenance and degree-controlled GO."""
import sys,csv,gzip,zipfile,json
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from scripts.publication.functional_error_attribution import (bh,go_annotations,degree_permutation_enrichment,
                                              selected_disappearing_gens,score_pair)
from scripts.publication.independent_phase_alignment import load_annotations,run
from scripts.publication.smtgnn_source_intake import inspect_zip


def test_bh_is_bounded():
    q=bh([.001,.05,.02,.6])
    assert all(0<=x<=1 for x in q)
    assert q[0]<=q[1]


def test_curated_GAF_filters_NOT_and_evidence(tmp_path):
    g=tmp_path/'sgd.gaf'
    def line(identifier,qual='',ev='IDA',aspect='P'):
        x=['SGD','S000001',identifier,qual,'GO:0000001','PMID:1',ev,'',aspect,'desc',identifier,'protein','taxon:559292','20261021','SGD','']
        return '\t'.join(x)+'\n'
    g.write_text('!gaf-version: 2.2\n'+line('YAL001C')+line('YAL002W','NOT')+line('YAL003W',ev='IEA')+line('YAL004W',aspect='F'))
    a=go_annotations(g)
    assert 'GO:0000001' in a['YAL001C']
    assert not a.get('YAL002W') and not a.get('YAL003W') and not a.get('YAL004W')


def test_degree_controlled_go_positive_and_coverage(tmp_path):
    genes=np.array([f'YAL{i:03d}C' for i in range(1,41)])
    degree=np.array([2,4,6,8,10]*8)
    delta=np.array([2.0]*20+[-1.0]*20)
    ann={g:{'GO:POS' if i<20 else 'GO:NEG'} for i,g in enumerate(genes)}
    rows,coverage=degree_permutation_enrichment(genes,degree,delta,ann,nperm=89)
    assert coverage==1
    result={r['go_id']:r for r in rows}
    assert result['GO:POS']['effect_vs_background']>result['GO:NEG']['effect_vs_background']
    with pytest.raises(ValueError,match='coverage'):
        degree_permutation_enrichment(genes,degree,delta,dict(list(ann.items())[:2]))


def test_selected_FP_from_exported_topK(tmp_path):
    p=tmp_path/'edge.csv.gz'
    with gzip.open(p,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['target_t','class','label','selected_topK','gene_u','gene_v'])
        w.writeheader();w.writerow(dict(target_t=32,**{'class':'disappearing'},label=0,selected_topK=1,gene_u='YAL001C',gene_v='YAL002W'))
        w.writerow(dict(target_t=31,**{'class':'disappearing'},label=0,selected_topK=1,gene_u='YAL001C',gene_v='YAL003W'))
    assert selected_disappearing_gens(p)=={'YAL001C':1,'YAL002W':1}


def test_phase_provenance_must_be_independent(tmp_path):
    p=tmp_path/'phase.csv'
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['snapshot_t','phase_label','reference','measurement_type']);w.writeheader()
        for t in range(36):w.writerow(dict(snapshot_t=t,phase_label=['OX','RB','RC'][t%3],reference='curated_dataset DOI:example',measurement_type='dissolved oxygen'))
    assert len(load_annotations(p))==36
    p.write_text(p.read_text().replace('OX','0',1))
    with pytest.raises(ValueError):load_annotations(p)


def test_author_archive_source_audit_and_path_guard(tmp_path):
    a=tmp_path/'code.zip';r=tmp_path/'report.json'
    with zipfile.ZipFile(a,'w') as z:z.writestr('repo/model.py','class SMTGNN: pass\n')
    result=inspect_zip(a,r)
    assert result['author_code_claim'].startswith('UNVERIFIED') and len(result['source_entries'])==1
    with zipfile.ZipFile(a,'w') as z:z.writestr('../evil.py','print(1)')
    with pytest.raises(ValueError,match='Unsafe'):inspect_zip(a,r)
