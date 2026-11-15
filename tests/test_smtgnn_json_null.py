"""Strict JSON serialization of unavailable transition metrics."""
import importlib.util
import json
import math
from pathlib import Path
import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/publication/smtgnn_matched.py'

def load_module():
    import sys
    sys.path.insert(0,str(SCRIPT.parents[2]/'src'))
    spec=importlib.util.spec_from_file_location('smtgnn_null_test',SCRIPT)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def sample():
    return {'dataset':'DPPIN-Lambert','threshold':.3,'best_validation_AP':.1,
            'steps':[{'positives':3,'AP':.2,'AUROC':.6,'recall_persistent':float('nan'),
                      'recall_reappeared':float('inf')},
                     {'positives':0,'AP':float('nan'),'AUROC':float('nan')}],
            'summary':{'mean_AP':.2,'mean_AUROC':.6,
                       'mean_recall_reappeared':float('nan')}}

def test_missing_metrics_are_null_and_logged(tmp_path):
    mod=load_module();p=tmp_path/'result.json'
    mod.json_atomic(p,sample())
    obj=json.loads(p.read_text(),parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert obj['steps'][0]['recall_persistent'] is None
    assert obj['steps'][0]['recall_reappeared'] is None
    assert obj['steps'][1]['AP'] is None
    assert obj['summary']['mean_recall_reappeared'] is None
    assert len(obj['undefined_metric_paths'])==5
    assert obj['summary']['mean_AP']==.2

def test_finite_metric_invariants(tmp_path):
    mod=load_module();p=tmp_path/'result.json'
    for broken in ('core','validation','other'):
        d=sample()
        if broken=='core':d['summary']['mean_AP']=float('nan')
        elif broken=='validation':d['best_validation_AP']=float('inf')
        else:d['steps'][0]['AP']=float('nan')
        with pytest.raises(ValueError):mod.json_atomic(p,d)
        assert not p.exists()

def test_existing_files_not_clobbered_on_bad_input(tmp_path):
    mod=load_module();p=tmp_path/'result.json'
    mod.json_atomic(p,sample());before=p.read_bytes()
    bad=sample();bad['threshold']=float('nan')
    with pytest.raises(ValueError):mod.json_atomic(p,bad)
    assert p.read_bytes()==before
