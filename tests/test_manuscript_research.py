"""Manuscript-specific regression guards, distinct from architecture smoke tests."""
import json
from pathlib import Path
import numpy as np
import pytest

from dppin.data import Dataset
from dppin.construction_audit import CONDITIONS, scored_conditions, audit_dataset
from dppin.protocol import TRAIN_SOURCES, VAL_SOURCES, TEST_SOURCES
from scripts.manuscript_tables import make_tables


def make_original_generated_dataset(seed=6,n=8):
    rng=np.random.default_rng(seed)
    S=rng.uniform(1, 100, size=(36,n)).astype(np.float32)
    keys=np.asarray([u*n+v for u in range(n) for v in range(u+1,n)],dtype=np.int64)
    pairs=np.stack((keys//n,keys%n),axis=1)
    graph=[{int(k):float(w) for k,w in zip(keys,scored_conditions(S,t,pairs)['published']) if w>0}
           for t in range(36)]
    return Dataset('unit',np.arange(n),np.asarray([f'g{i}' for i in range(n)]),S,graph,
                   'source',keys,'original')


def test_generator_counterfactuals_keep_original_target_fixed():
    d=make_original_generated_dataset()
    rows=audit_dataset(d)
    assert len(rows)==36*len(CONDITIONS)
    assert all(r['jaccard_with_published']==1 for r in rows if r['condition']=='published')
    assert all(r['symmetric_difference']==0 for r in rows if r['condition']=='published')
    assert all(r['n_static_pairs']==len(d.static_keys) for r in rows)
    # Original t=11,23,35 correlation does not use future expression.
    for r in rows:
        if r['phase']==11 and r['condition']=='corr_forecast':
            assert r['jaccard_with_published']==1
    assert all(r['is_online'] for r in rows if r['condition']=='both_forecast')


def test_generator_online_interventions_ignore_changes_after_source():
    d=make_original_generated_dataset()
    pair=np.array([[0,1],[0,2],[3,7]])
    for t in (2,11,13,23,24,34):
        a=scored_conditions(d.expression,t,pair)
        changed=d.expression.copy()
        changed[t+1:]+=np.linspace(0,250,changed[t+1:].size).reshape(changed[t+1:].shape)
        b=scored_conditions(changed,t,pair)
        np.testing.assert_allclose(a['both_forecast'],b['both_forecast'])
        np.testing.assert_allclose(a['causal_rolling'],b['causal_rolling'])


def test_cycle_heldout_targets_are_exact_cycle_members():
    assert all(0 <=t+1<=11 for t in TRAIN_SOURCES)
    assert [t+1 for t in VAL_SOURCES]==list(range(12,24))
    assert [t+1 for t in TEST_SOURCES]==list(range(24,36))
    assert len(TRAIN_SOURCES)==9 and len(VAL_SOURCES)==len(TEST_SOURCES)==12


def test_manuscript_tables_read_result_json_and_refuse_incomplete_sweep(tmp_path):
    path=tmp_path/'results'/'causal'/'static_all'/'DPPIN-Ito'/'GCNGRU'/'seed42'
    path.mkdir(parents=True)
    test_rows=[{'source_t':t,'target_t':t+1,'n_candidates':12,'positives':3,'negatives':9,
                'prevalence':.25,'coverage':1.,'AP':.4,'random_AP':.25,
                'recall_persistent':.6,'recall_reappeared':.4} for t in TEST_SOURCES]
    summary={'mean_AP':.4,'mean_random_AP':.25,'mean_F1':.35,'mean_MCC':.1,
             'mean_AUROC':.65,'mean_recall_persistent':.6,'mean_recall_reappeared':.4}
    from dppin.protocol import PROTOCOL_ID
    (path/'result.json').write_text(json.dumps({'dataset':'DPPIN-Ito','model':'GCNGRU',
        'seed':42,'network_mode':'causal','protocol':{'id':PROTOCOL_ID},
        'config':{'universe':'static_all'},'steps':test_rows,'summary':summary}))
    with pytest.raises(ValueError,match='Incomplete neural sweep'):
        make_tables(tmp_path/'results',tmp_path/'tables',net='causal')
    dest=make_tables(tmp_path/'results',tmp_path/'tables',net='causal',allow_partial=True)
    assert (dest/'table1_candidate_distribution.csv').exists()
    assert (dest/'table2_model_performance.csv').exists()
    assert (dest/'figure2_per_transition_AP.csv').exists()
    assert len((dest/'table1_candidate_distribution.csv').read_text().splitlines())==13
