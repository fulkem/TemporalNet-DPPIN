"""Regression tests for the CPU-only fixed-target generator audit."""
import numpy as np
import pytest

from dppin.construction_audit import scored_conditions
from dppin.data import Dataset
from dppin.rules import seasonal_forecast, generated_scores
from dppin.protocol import PROTOCOL_ID, TEST_SOURCES
from scripts.generator_information_audit import rows_for_dataset, dataset_summary


def synthetic_original(seed=123):
    rng = np.random.default_rng(seed)
    S = rng.uniform(1, 120, (36, 12)).astype('float32')
    n=S.shape[1]
    keys=np.array([u*n+v for u in range(n) for v in range(u+1,n)],dtype=np.int64)
    pairs=np.stack((keys//n,keys%n),axis=1)
    edges=[]
    for t in range(36):
        weights=scored_conditions(S,t,pairs)['published']
        edges.append({int(key):float(w) for key,w in zip(keys,weights) if w>0})
    return Dataset('synthetic',np.arange(n),np.asarray([f'gene{i}' for i in range(n)]),
                   S,edges,'synthetic_hash',keys,'original',None,PROTOCOL_ID)


def test_fixed_target_audit_stays_in_cycle3_and_is_matched():
    d=synthetic_original()
    rows=rows_for_dataset(d)
    assert len(rows)==12*5
    assert sorted(set(r['target_t'] for r in rows))==list(range(24,36))
    assert all(r['n_candidates']==len(d.static_keys) for r in rows)
    assert all(r['dataset']=='synthetic' for r in rows)
    assert all((r['AP_published_current_input']==r['AP_current_input_for_next_original_target'])
               or (np.isnan(r['AP_published_current_input']) and np.isnan(r['AP_current_input_for_next_original_target']))
               for r in rows if r['condition']=='published')
    assert all(abs(r['delta_AP_vs_published']) < 1e-12 or np.isnan(r['delta_AP_vs_published'])
               for r in rows if r['condition']=='published')
    summary=dataset_summary(rows)
    assert len(summary)==5
    assert all(s['n_test_transitions']==len(TEST_SOURCES) for s in summary)


def test_online_conditions_are_invariant_to_unseen_future_expression():
    d=synthetic_original()
    keys=d.static_keys
    pairs=np.stack((keys//d.n,keys%d.n),axis=1)
    for t in (23,24,27,34):
        original=scored_conditions(d.expression,t,pairs)
        changed=d.expression.copy()
        changed[t+1:]=np.random.default_rng(t).uniform(10,2000,changed[t+1:].shape)
        revised=scored_conditions(changed,t,pairs)
        np.testing.assert_allclose(original['both_forecast'],revised['both_forecast'])
        np.testing.assert_allclose(original['causal_rolling'],revised['causal_rolling'])


def test_wrong_protocol_or_target_mode_rejected():
    d=synthetic_original()
    d.network_mode='causal'
    with pytest.raises(ValueError,match='original'):
        rows_for_dataset(d)
    d.network_mode='original'
    d.protocol_id='old_split'
    with pytest.raises(ValueError,match='Expected'):
        rows_for_dataset(d)


def test_reconstruction_mismatch_is_fatal():
    d=synthetic_original()
    key = int(d.static_keys[0])
    d.edges[23][key] = d.edges[23].get(key, 0.0) + 0.5
    with pytest.raises(ValueError,match='do not match'):
        rows_for_dataset(d)


def test_cli_writes_only_cpu_diagnostics(tmp_path, monkeypatch):
    from scripts import generator_information_audit as audit
    d=synthetic_original()
    monkeypatch.setattr(audit,'NAMES',['synthetic'])
    monkeypatch.setattr(audit,'load',lambda path:d)
    transitions=tmp_path/'steps.csv'
    summary=tmp_path/'summary.csv'
    audit.main(['--output',str(transitions),'--summary-output',str(summary)])
    import csv
    with transitions.open(newline='') as handle:
        records=list(csv.DictReader(handle))
    with summary.open(newline='') as handle:
        overview=list(csv.DictReader(handle))
    assert len(records)==60 and len(overview)==5
    assert all(r['protocol_id']==PROTOCOL_ID for r in records)


def test_seasonal_expression_forecast_is_unchanged_by_true_future():
    d=synthetic_original()
    pairs=np.stack((d.static_keys//d.n,d.static_keys%d.n),axis=1)
    for t in (23,24,29,34):
        unmodified=generated_scores(seasonal_forecast(d.expression,t),t+1,pairs,soft=True)
        altered=d.expression.copy()
        altered[t+1:]+=np.random.default_rng(t).uniform(0,500,altered[t+1:].shape)
        future_changed=generated_scores(seasonal_forecast(altered,t),t+1,pairs,soft=True)
        np.testing.assert_allclose(unmodified,future_changed,atol=0,rtol=0)

def test_seasonal_tiebreak_ap_is_consistent_across_conditions():
    rows=rows_for_dataset(synthetic_original())
    for t in TEST_SOURCES:
        subset=[r for r in rows if r['source_t']==t]
        assert len(subset)==5
        assert len({r['seasonal_soft_AP_existing_edge_weight_tiebreak'] for r in subset})<=1
        assert len({r['seasonal_soft_AP_no_edge_weight_tiebreak'] for r in subset})<=1
