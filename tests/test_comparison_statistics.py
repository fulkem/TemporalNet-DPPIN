import json
import pytest
from dppin.protocol import PROTOCOL_ID
from scripts.compare_models import compare


def test_paired_bootstrap_uses_datasets_not_runs(tmp_path):
    root=tmp_path/'results'/'static_all'
    for d in ('A','B'):
        for name,seed,ap in [('rule_seasonal_soft','baseline',.2),
                             ('GCNGRU','seed42',.4),('GCNGRU','seed43',.6)]:
            path=root/d/name/seed/'result.json';path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps({'network_mode':'causal','universe':'static_all',
                                        'model':name,'dataset':d,'protocol':{'id':PROTOCOL_ID},'summary':{'mean_AP':ap}}))
    values=compare(tmp_path/'results',reps=100,seed=5)
    assert len(values)==1
    assert values[0]['model']=='GCNGRU'
    assert values[0]['datasets']==2
    assert values[0]['seeds_min']==2
    assert values[0]['mean_AP_difference']==pytest.approx(.3)
    assert values[0]['paired_dataset_bootstrap_CI_lower']==pytest.approx(.3)


def _write(root, net, d, model, seed, ap, val=None):
    path = root / net / 'static_all' / d / model / seed / 'result.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {'network_mode': net, 'universe': 'static_all', 'model': model, 'dataset': d,
           'seed': None if seed == 'baseline' else int(seed[4:]), 'protocol': {'id':PROTOCOL_ID}, 'summary': {'mean_AP': ap}}
    if val is not None:
        rec.update({'validation_AP': val, 'non_forecast': model == 'oracle_expression'})
    path.write_text(json.dumps(rec))


def test_reference_chosen_on_validation_and_lookahead_pairs_same_targets(tmp_path):
    from scripts.compare_models import analyse
    for net, gnn in (('original', .50), ('hybrid', .40)):
        for d in ('A', 'B', 'C'):
            _write(tmp_path, net, d, 'rule_seasonal_soft', 'baseline', .20, val=.30)   # best on validation
            _write(tmp_path, net, d, 'phase_frequency', 'baseline', .45, val=.10)      # best on TEST: must not be chosen
            _write(tmp_path, net, d, 'oracle_expression', 'baseline', 1., val=1.)     # never a reference
            for s, delta in (('seed42', 0.), ('seed43', .02)):
                _write(tmp_path, net, d, 'GCNGRU', s, gnn + delta)
                _write(tmp_path, net, d, 'GCNGRUNoTopo', s, gnn - .1 + delta)
                _write(tmp_path, net, d, 'ExprEdgeMLP', s, .3 + delta)
                _write(tmp_path, net, d, 'ExprMLP', s, .25 + delta)
    rows = analyse(tmp_path, networks=('original', 'hybrid'), reps=200)
    refs = {r['reference_selected_on_validation'] for r in rows if r['table'] == 'vs_reference'}
    assert refs == {'rule_seasonal_soft'}
    mp = [r for r in rows if r['table'] == 'decomposition' and r['quantity'] == 'message-passing value']
    assert all(abs(r['mean_AP_difference'] - .1) < 1e-9 for r in mp)
    look = {r['quantity']: r for r in rows if r['table'] == 'input_construction'}
    assert abs(look['GCNGRU']['mean_AP_difference'] - .10) < 1e-9
    assert abs(look['ExprMLP']['mean_AP_difference']) < 1e-9
