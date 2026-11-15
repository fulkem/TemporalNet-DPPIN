
#!/usr/bin/env python3
"""Frozen, zero-shot cross-PPI evaluation for GCN-GRU/GAT-GRU.

Source: trained model and source-only validation threshold.
Target: observed graph history and held-out test labels.
No target optimizer or target checkpoint selection.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dppin.data import load, features_for_protocol
from dppin.models import LinkModel
from dppin.train import graph_inputs, probabilities
from dppin.candidates import build
from dppin.evaluation import summarize_step, aggregate_steps
from dppin.protocol import TEST_SOURCES, TRAIN_END, PROTOCOL_ID


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-data", required=True)
    p.add_argument("--target-data", required=True)
    p.add_argument("--source-result", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    source = load(Path(args.source_data))
    target = load(Path(args.target_data))
    result_path = Path(args.source_result)
    source_result = json.loads(result_path.read_text())

    model_name = source_result["model"]
    cfg = source_result["config"]

    if model_name not in ("GCNGRU", "GATGRU"):
        raise ValueError("This evaluator supports GCNGRU/GATGRU")

    if source.name == target.name:
        raise ValueError("Source and target must be different")

    if source.steps != 36 or target.steps != 36:
        raise ValueError("Expected 36 snapshots")

    if source.protocol_id != PROTOCOL_ID:
        raise ValueError("Source protocol mismatch")

    if target.protocol_id != PROTOCOL_ID:
        raise ValueError("Target protocol mismatch")

    if source.network_mode != target.network_mode:
        raise ValueError("Use matching graph regimes")

    if source_result["dataset"] != source.name:
        raise ValueError("Source identity mismatch")

    if source_result["source_sha256"] != source.source_hash:
        raise ValueError("Source data checksum mismatch")

    if cfg["source_sha256"] != source.source_hash:
        raise ValueError("Checkpoint config source mismatch")

    if cfg["network_mode"] != target.network_mode:
        raise ValueError("Construction mismatch")

    backend = source_result["model_backend"]["backend"]
    if backend != "independent":
        raise ValueError("Expected independent composite backend")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device_name)

    x_np = features_for_protocol(
        target,
        cfg["features"],
        history=cfg["history"],
        train_end=TRAIN_END
    )
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)

    model = LinkModel(
        model_name,
        hidden=cfg["hidden"],
        in_dim=x.shape[-1],
        kl_weight=cfg["kl_weight"],
        recon_weight=cfg["recon_weight"],
        backend=backend
    ).to(device)

    checkpoint_path = result_path.with_name("best.pt")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    if checkpoint["config"] != cfg:
        raise ValueError("Checkpoint and result configs differ")

    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    # Target graph construction is independent of source node count.
    ablation = cfg.get("input_ablation", "full")
    graphs = graph_inputs(target, device, ablation)

    # Use source-trained configuration and source-selected threshold.
    window = cfg["window"]
    protocol_seed = cfg["protocol_seed"]
    threshold = float(source_result["threshold"])

    if not np.isfinite(threshold):
        raise ValueError("Invalid source threshold")

    test_steps = []

    with torch.no_grad():
        for t in TEST_SOURCES:
            candidates = build(
                target,
                t,
                protocol_seed=protocol_seed,
                universe="static_all"
            )

            predicted = probabilities(
                model,
                graphs,
                x,
                t,
                candidates,
                window,
                device,
                first=2,
                input_ablation=ablation
            )

            step = summarize_step(
                t, candidates, predicted, threshold
            )
            test_steps.append(step)

    summary = aggregate_steps(test_steps)

    output = {
        "experiment": "zero_shot_cross_network_transfer",
        "source_dataset": source.name,
        "target_dataset": target.name,
        "source_sha256": source.source_hash,
        "target_sha256": target.source_hash,
        "network_mode": target.network_mode,
        "model": model_name,
        "seed": source_result["seed"],
        "source_checkpoint": str(checkpoint_path),
        "source_best_validation_AP":
            source_result["best_validation_AP"],
        "threshold_origin": "source_validation_only",
        "threshold": threshold,
        "target_parameter_updates": 0,
        "target_checkpoint_selection": False,
        "candidate_universe": "static_all",
        "test_target_range": [24, 35],
        "config": cfg,
        "steps": test_steps,
        "summary": summary
    }

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Handle metrics undefined for a subset with no eligible positives.
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        return v

    destination.write_text(
        json.dumps(clean(output), indent=2, allow_nan=False)
    )

    print(
        f"{source.name} -> {target.name}",
        model_name,
        "mean_AP:",
        summary["mean_AP"]
    )


if __name__ == "__main__":
    main()

