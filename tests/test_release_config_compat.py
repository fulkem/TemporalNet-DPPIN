"""Regression tests for v3 full-input saved-run compatibility."""
from dppin.train import _compatible_saved_config

def test_legacy_full_input_is_compatible():
    current = {"source_sha256": "a", "epochs": 80, "input_ablation": "full"}
    legacy = {"source_sha256": "a", "epochs": 80}
    assert _compatible_saved_config(legacy, current)

def test_never_mislabel_an_ablation():
    current = {"source_sha256": "a", "epochs": 80, "input_ablation": "no_topology"}
    legacy = {"source_sha256": "a", "epochs": 80}
    assert not _compatible_saved_config(legacy, current)
    assert not _compatible_saved_config({**legacy, "input_ablation": "full"}, current)

def test_other_config_changes_are_rejected():
    current = {"source_sha256": "a", "epochs": 80, "input_ablation": "full"}
    assert not _compatible_saved_config({"source_sha256": "b", "epochs": 80}, current)
    assert not _compatible_saved_config(None, current)
