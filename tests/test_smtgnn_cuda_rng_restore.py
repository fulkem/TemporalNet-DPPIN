"""Regression tests for RNG restoration from device-mapped checkpoints."""
import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/publication/smtgnn_matched.py'


def module():
    spec=importlib.util.spec_from_file_location('smtgnn_cuda_resume_test',SCRIPT)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_saved_rng_bytes_preserved_on_cpu(monkeypatch):
    mod=module()
    saved=torch.arange(64,dtype=torch.uint8)
    passed=[]
    monkeypatch.setattr(torch.cuda,'device_count',lambda: 1)
    monkeypatch.setattr(torch.cuda,'set_rng_state_all',lambda states: passed.extend(states))
    mod.restore_cuda_rng_states([saved])
    assert len(passed)==1
    assert passed[0].device.type=='cpu'
    assert passed[0].dtype==torch.uint8
    assert torch.equal(passed[0],saved)


def test_invalid_state_is_not_silently_reseeded(monkeypatch):
    mod=module()
    monkeypatch.setattr(torch.cuda,'device_count',lambda: 1)
    for invalid in ([],[None],[torch.ones(32,dtype=torch.float32)],
                    [torch.ones((2,2),dtype=torch.uint8)]):
        with pytest.raises(TypeError):mod.restore_cuda_rng_states(invalid)


def test_wrong_gpu_count_is_detected(monkeypatch):
    mod=module()
    monkeypatch.setattr(torch.cuda,'device_count',lambda: 2)
    with pytest.raises(RuntimeError,match='GPU count changed'):
        mod.restore_cuda_rng_states([torch.arange(16,dtype=torch.uint8)])
