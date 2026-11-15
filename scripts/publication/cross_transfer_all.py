#!/usr/bin/env python3
"""Frozen cross-network transfer for DPPIN neural architectures.

Supports:
  independent: GCNGRU, GATGRU
  author:      GConvGRU, EvolveGCNH, EvolveGCNO
  paper_port:  DySAT, VGRNN

SMTGNN uses cross_transfer_smtgnn.py separately.
No training, target validation, or target checkpoint selection.
"""

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import torch

from dppin.data import load, features_for_protocol
from dppin.models import LinkModel
from dppin.paper_ports import DySATPaperPort, VGRNNPaperPort
from dppin.train import graph_inputs, tensorize_candidates
from dppin.candidates import build
from dppin.evaluation import summarize_step, aggregate_steps
from dppin.protocol import (
    FIRST_SOURCE, TRAIN_END, TEST_SOURCES, PROTOCOL_ID
)


BACKENDS = {
    "GCNGRU": ("results_composite_holdout", "independent"),
    "GATGRU": ("results_composite_holdout", "independent"),
    "GConvGRU": ("results_reference_holdout", "author"),
    "EvolveGCNH": ("results_reference_holdout", "author"),
    "EvolveGCNO": ("results_reference_holdout", "author"),
    "DySAT": ("results_paper_ports", "paper_port"),
    "VGRNN": ("results_paper_ports", "paper_port"),
}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def make_model(name, backend, cfg, input_dim):
    hidden = int(cfg["hidden"])

    if backend == "paper_port":
        if name == "DySAT":
            return DySATPaperPort(input_dim, hidden)
        if name == "VGRNN":
            return VGRNNPaperPort(input_dim, hidden)
        raise ValueError("Unsupported paper port: " + name)

    return LinkModel(
        name,
        hidden=hidden,
        in_dim=input_dim,
        kl_weight=float(cfg.get("kl_weight", 0.01)),
        recon_weight=float(cfg.get("recon_weight", 0.1)),
        backend=backend
    )


def score_candidates(model, backend, graphs, x, t,
                     candidate, cfg, device):
    window = int(cfg["window"])
    idx = list(range(
        max(FIRST_SOURCE, t - window + 1),
        t + 1
    ))

    ablation = cfg.get("input_ablation", "full")
    pairs, weights, _ = tensorize_candidates(
        candidate, device, ablation
    )

    with torch.no_grad():
        result = model(
            [graphs[j] for j in idx],
            x, idx, pairs, weights
        )

        if backend == "paper_port":
            logits = result
        else:
            logits, _ = result

        return logits.sigmoid().detach().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-data", required=True)
    parser.add_argument("--target-data", required=True)
    parser.add_argument("--source-result", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    source = load(Path(args.source_data))
    target = load(Path(args.target_data))

    result_path = Path(args.source_result)
    source_result = json.loads(result_path.read_text())

    model_name = source_result["model"]
    if model_name not in BACKENDS:
        raise ValueError(f"Unsupported architecture: {model_name}")

    _, expected_backend = BACKENDS[model_name]
    cfg = source_result["config"]

    provenance = source_result["model_backend"]
    actual_backend = provenance["backend"]

    if actual_backend != expected_backend:
        raise ValueError(
            f"Backend mismatch: expected {expected_backend}, "
            f"found {actual_backend}"
        )

    if source.name == target.name:
        raise ValueError("Source and target must differ")

    if source.steps != 36 or target.steps != 36:
        raise ValueError("Expected 36 snapshots")

    if source.protocol_id != PROTOCOL_ID:
        raise ValueError("Source protocol mismatch")

    if target.protocol_id != PROTOCOL_ID:
        raise ValueError("Target protocol mismatch")

    if source.network_mode != target.network_mode:
        raise ValueError("Construction mismatch")

    if source_result["dataset"] != source.name:
        raise ValueError("Incorrect source dataset")

    if source_result["source_sha256"] != source.source_hash:
        raise ValueError("Source dataset hash mismatch")

    if cfg["source_sha256"] != source.source_hash:
        raise ValueError("Configuration source hash mismatch")

    if cfg["network_mode"] != target.network_mode:
        raise ValueError("Configuration construction mismatch")

    if cfg["universe"] != "static_all":
        raise ValueError("Expected static_all candidate universe")

    if cfg.get("input_ablation", "full") != "full":
        raise ValueError("Only full-input checkpoints are used")

    if source_result.get("protocol", {}).get("id") != PROTOCOL_ID:
        raise ValueError("Result protocol mismatch")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    # Reconstruct node features from TARGET observations.
    # Normalization uses target snapshots 0..11 only.
    features = features_for_protocol(
        target,
        cfg["features"],
        history=int(cfg["history"]),
        train_end=TRAIN_END
    )
    x = torch.tensor(
        features, dtype=torch.float32, device=device
    )

    model = make_model(
        model_name, actual_backend, cfg, x.shape[-1]
    ).to(device)

    checkpoint_path = result_path.with_name("best.pt")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    if checkpoint["config"] != cfg:
        raise ValueError("Checkpoint config mismatch")

    model.load_state_dict(
        checkpoint["model_state"], strict=True
    )

    # Freeze all source-trained parameters.
    model.requires_grad_(False)
    model.eval()

    # Use the TARGET's observed graph sequence.
    graphs = graph_inputs(target, device, "full")

    threshold = float(source_result["threshold"])
    if not np.isfinite(threshold):
        raise ValueError("Invalid source threshold")

    test_steps = []

    for t in TEST_SOURCES:
        candidates = build(
            target,
            t,
            protocol_seed=int(cfg["protocol_seed"]),
            universe="static_all"
        )

        predicted = score_candidates(
            model, actual_backend, graphs, x,
            t, candidates, cfg, device
        )

        step = summarize_step(
            t, candidates, predicted, threshold
        )
        test_steps.append(step)

    if [r["target_t"] for r in test_steps] != list(range(24, 36)):
        raise ValueError("Incorrect test transition sequence")

    summary = aggregate_steps(test_steps)

    if not np.isfinite(summary["mean_AP"]):
        raise ValueError("Nonfinite transfer AP")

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
        "model_backend": provenance,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "source_best_validation_AP":
            source_result["best_validation_AP"],
        "threshold_origin": "source_validation_only",
        "threshold": threshold,
        "target_parameter_updates": 0,
        "target_checkpoint_selection": False,
        "target_feature_normalization":
            "target_cycle1_expression",
        "candidate_universe": "static_all",
        "protocol_id": PROTOCOL_ID,
        "test_target_range": [24, 35],
        "config": cfg,
        "steps": test_steps,
        "summary": summary
    }

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    destination.write_text(
        json.dumps(clean(output), indent=2, allow_nan=False)
    )

    print(
        f"COMPLETE {source.name} -> {target.name} "
        f"{model_name} seed{source_result['seed']} "
        f"{target.network_mode} "
        f"AP={summary['mean_AP']:.6f}",
        flush=True
    )


if __name__ == "__main__":
    main()
