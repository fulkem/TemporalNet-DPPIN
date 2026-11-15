"""Regression tests: the baseline's two candidate universes must not collide."""
import importlib.util
import json
from pathlib import Path
import pytest
from dppin.protocol import TEST_SOURCES, PROTOCOL_ID

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/publication/transition_model_analysis.py'
spec = importlib.util.spec_from_file_location('transition_model_analysis', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def result(root, universe, model='edge_weight', seed=None, suffix=None):
    path = root / universe / (suffix or 'result.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        'protocol': {'id': PROTOCOL_ID}, 'universe': universe,
        'network_mode': 'causal', 'dataset': 'DPPIN-Babu', 'model': model,
        'seed': seed, 'steps': [
            {'source_t': t, 'target_t': t+1, 'AP': 0.2,
             'prevalence': 0.1, 'positives': 10, 'n_candidates': 100}
            for t in TEST_SOURCES],
    }
    path.write_text(json.dumps(data))
    return path


def test_primary_universe_skips_historical(tmp_path):
    root = tmp_path/'results'
    result(root, 'static_all')
    result(root, 'historical')
    rows = list(mod.rows([root]))
    assert len(rows) == 12
    assert {r['universe'] for r in rows} == {'static_all'}
    assert all(r['seed'] == 'baseline' for r in rows)


def test_all_universes_are_distinct(tmp_path):
    root = tmp_path/'results'
    result(root, 'static_all')
    result(root, 'historical')
    rows = list(mod.rows([root], universe='all'))
    assert len(rows) == 24
    assert {r['universe'] for r in rows} == {'static_all', 'historical'}


def test_neural_config_universe_supported(tmp_path):
    p = result(tmp_path, 'static_all', model='GConvGRU', seed=42)
    data = json.loads(p.read_text())
    data.pop('universe')
    data['config'] = {'universe': 'static_all'}
    p.write_text(json.dumps(data))
    rows = list(mod.rows([tmp_path]))
    assert len(rows) == 12
    assert {r['seed'] for r in rows} == {42}


def test_true_duplicates_raise(tmp_path):
    root = tmp_path/'results'
    p = result(root, 'static_all')
    copy = root/'copy'/'result.json'
    copy.parent.mkdir()
    copy.write_bytes(p.read_bytes())
    with pytest.raises(ValueError, match='Duplicate result for the SAME universe'):
        list(mod.rows([root]))


def test_missing_universe_fails(tmp_path):
    p = result(tmp_path, 'static_all')
    data = json.loads(p.read_text())
    data.pop('universe')
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Missing/unknown candidate universe'):
        list(mod.rows([tmp_path]))


def test_wrong_future_target_fails(tmp_path):
    p = result(tmp_path, 'static_all')
    data = json.loads(p.read_text())
    data['steps'][0]['target_t'] = 25
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Off-protocol'):
        list(mod.rows([tmp_path]))
