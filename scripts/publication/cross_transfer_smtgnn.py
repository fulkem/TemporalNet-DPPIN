
#!/usr/bin/env python3
"""Zero-shot SM-TGNN transfer using the existing author-class adapter."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import smtgnn_matched as sm

from dppin.data import load, features_for_protocol
from dppin.candidates import build
from dppin.protocol import TEST_SOURCES, TRAIN_END, PROTOCOL_ID
from dppin.evaluation import summarize_step, aggregate_steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-data", required=True)
    p.add_argument("--target-data", required=True)
    p.add_argument("--source-result", required=True)
    p.add_argument("--author-zip", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    source = load(a.source_data)
    target = load(a.target_data)
    result_path = Path(a.source_result)
    previous = json.loads(result_path.read_text())
    cfg = previous["config"]

    assert source.name != target.name
    assert source.network_mode == target.network_mode
    assert source.protocol_id == target.protocol_id == PROTOCOL_ID
    assert previous["dataset"] == source.name
    assert previous["model"] == "SMTGNN"
    assert previous["source_sha256"] == source.source_hash
    assert cfg["source_sha256"] == source.source_hash

    device = torch.device(a.device)

    AuthorClass, provenance = sm.load_author_model_class(
        Path(a.author_zip)
    )

    if provenance["models_sha256"] != cfg["author_models_sha256"]:
        raise ValueError("SM-TGNN author source hash mismatch")

    features = features_for_protocol(
        target, "history_phase", history=12, train_end=TRAIN_END
    )
    x = torch.tensor(features, device=device, dtype=torch.float32)
    graphs = sm.build_observed(target, device)

    model = AuthorClass(
        input_dim=x.shape[-1],
        num_gnn_layers=2,
        hidden_dim=cfg["hidden"],
        state_dim=cfg["state_dim"],
        max_states=12
    ).to(device)

    ckpt_path = result_path.with_name("best.pt")
    checkpoint = torch.load(
        ckpt_path, map_location="cpu", weights_only=False
    )

    if checkpoint["config"] != cfg:
        raise ValueError("Checkpoint configuration mismatch")

    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    model.state_memory.clear()

    candidates = {
        t: build(target, t, universe="static_all")
        for t in TEST_SOURCES
    }

    # Rebuild memory from Lambert's observed snapshots for
    # each source time; no Lambert optimizer is created.
    with torch.no_grad():
        predictions = sm.evaluate(
            model, x, graphs, candidates, TEST_SOURCES, device
        )

    threshold = float(previous["threshold"])
    steps = [
        summarize_step(t, candidates[t], predictions[t], threshold)
        for t in TEST_SOURCES
    ]
    summary = aggregate_steps(steps)

    output = {
        "experiment": "zero_shot_smtgnn_transfer",
        "source": source.name,
        "target": target.name,
        "source_sha256": source.source_hash,
        "target_sha256": target.source_hash,
        "network_mode": target.network_mode,
        "model": "SMTGNN",
        "seed": previous["seed"],
        "source_checkpoint": str(ckpt_path),
        "author_models_sha256": provenance["models_sha256"],
        "memory_policy": "rebuild_from_target_observed_inputs",
        "target_parameter_updates": 0,
        "threshold_origin": "source_validation_only",
        "threshold": threshold,
        "steps": steps,
        "summary": summary
    }

    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        if isinstance(v, np.integer):
            return int(v)
        return v

    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(output), indent=2))

    print(
        "SM-TGNN transfer:",
        source.name, "->", target.name,
        "AP =", summary["mean_AP"]
    )


if __name__ == "__main__":
    main()

