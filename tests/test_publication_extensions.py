import csv,json
from pathlib import Path
import numpy as np
import pytest
from dppin.data import Dataset
from dppin.models import Graph,LinkModel
from dppin.protocol import TRAIN_SOURCES,VAL_SOURCES,TEST_SOURCES
from scripts.publication.plan_models import plan
from scripts.publication.biological_diagnostics import step_rows,gene_rows,bh,enrich_go
from scripts.publication.information_ablation import score_channel_perturbation,CONDITIONS
from scripts.publication.smtgnn_bridge import export,import_predictions
from scripts.publication.summarize_existing import gather


def toy():
    rng=np.random.default_rng(88)
    n=8;keys=np.array([i*n+j for i in range(n) for j in range(i+1,n)],dtype=np.int64)
    edges=[{int(k):.75 for k in keys if rng.random()<.24} for _ in range(36)]
    return Dataset('toy',np.arange(n),np.array([f'Y{j}' for j in range(n)]),
                   rng.uniform(1,5,(36,n)).astype('float32'),edges,'toyhash',keys,'causal',None,
                   'cycle1_train_cycle2_validation_cycle3_test_v1')


def test_manifest_is_only_missing_composites(tmp_path):
    p=tmp_path/'plan.csv'
    assert plan(p)==216
    rows=list(csv.DictReader(p.open()))
    assert set(x['model'] for x in rows)=={'GCNGRU','GATGRU'}
    assert len({(x['network'],x['dataset'],x['model'],x['seed']) for x in rows})==216
    with pytest.raises(ValueError):plan(p,('DySAT','VGRNN'))


def test_biology_respects_cycles():
    d=toy(); rows=list(step_rows(d)); genes=list(gene_rows(d))
    assert len(rows)==36 and len(genes)==8
    assert [r['cycle'] for r in rows]==[1]*12+[2]*12+[3]*12
    assert [r['phase'] for r in rows]==list(range(12))*3
    assert all(r['input_edges']>=0 for r in rows)
    assert all(0<=r['previous_cycle_jaccard']<=1 for r in rows[12:])
    assert all(-1<=r['same_phase_cycle12_correlation']<=1 for r in genes)


def test_frozen_channel_ablation_changes_no_targets():
    rng=np.random.default_rng(0)
    gs=[Graph([[0,1],[1,2]],8,'cpu') for _ in range(35)]
    x=__import__('torch').randn(36,8,14)
    from dppin.candidates import build
    d=toy();c=build(d,23,universe='static_all')
    m=LinkModel('GCNGRU',hidden=16,in_dim=14).eval()
    out={key:score_channel_perturbation(m,gs,x,c,23,1,key,'cpu') for key in CONDITIONS}
    assert all(y.shape==(len(c.labels),) for y in out.values())
    assert not np.allclose(out['full'],out['no_topology'])
    assert np.array_equal(c.labels,build(d,23,universe='static_all').labels)


def test_smtgnn_export_and_strict_import(tmp_path):
    d=toy();p=tmp_path/'sm';assert export(d,p)==33
    assert len(list(p.glob('train_*.npz')))==len(TRAIN_SOURCES)
    assert len(list(p.glob('validation_*.npz')))==len(VAL_SOURCES)
    assert len(list(p.glob('test_*.npz')))==len(TEST_SOURCES)
    with np.load(p/'test_t23.npz') as z: assert 'labels' not in z
    pred=tmp_path/'p.csv'
    with pred.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['source_t','candidate_index','score'])
        for t in TEST_SOURCES:
            vals=np.load(p/f'test_t{t:02d}.npz',allow_pickle=False)
            for i in range(len(vals['pairs'])):w.writerow([t,i,float(i)/10000])
    m=tmp_path/'meta.json'
    m.write_text(json.dumps({'implementation':'SM-TGNN','upstream_commit':'abc123',
          'cycle1_train_only':True,'cycle2_selection_only':True}))
    assert len(import_predictions(d,pred,m))==12
    m.write_text('{}')
    with pytest.raises(ValueError):import_predictions(d,pred,m)


def test_bh_is_bounded():
    x=bh([.01,.02,.5,1.0]);assert len(x)==4 and all(0<=v<=1 for v in x)
