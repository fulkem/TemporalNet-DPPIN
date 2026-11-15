"""Train one dataset/model/seed with causal graph inputs and held-out test metrics."""
from __future__ import annotations
import csv
import json
import os
import random
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .candidates import build
from .data import Dataset, features_for_protocol
from .protocol import (FIRST_SOURCE, TRAIN_END, TRAIN_SOURCES, VAL_SOURCES,
                       TEST_SOURCES, PROTOCOL_ID)
from .evaluation import aggregate_steps, average_precision, select_threshold, summarize_step
from .models import Graph, LinkModel, ALL_MODELS, IMPLEMENTATION_VERSION


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def python_environment():
    result = {"torch": torch.__version__, "numpy": np.__version__,
              "cuda_runtime": str(torch.version.cuda), "cuda_available": torch.cuda.is_available(),
              "job_id": os.getenv("SLURM_JOB_ID"), "hostname": os.uname().nodename}
    try:
        result["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        result["git_revision"] = "not recorded"
    return result


def edges_as_array(d: Dataset, t):
    n = d.n
    # model inputs only: in hybrid mode these are the causal graphs, never the targets
    return np.array([(key // n, key % n) for key in d.inputs[t]], dtype=np.int64).reshape(-1, 2)


ABLATION_MODES = ('full', 'no_topology', 'no_edge_weight', 'neither')


def validate_ablation(mode):
    if mode not in ABLATION_MODES:
        raise ValueError(f'Unknown information ablation: {mode}')
    return mode


def graph_inputs(dataset, device, ablation='full'):
    """For topology ablations remove inter-node edges at every observed snapshot."""
    validate_ablation(ablation)
    masked = ablation in ('no_topology', 'neither')
    empty = np.empty((0, 2), dtype=np.int64)
    return [Graph(empty if masked else edges_as_array(dataset, t), dataset.n, device)
            for t in range(35)]


def tensorize_candidates(candidate, device, ablation='full'):
    validate_ablation(ablation)
    weights = torch.as_tensor(candidate.weights, dtype=torch.float32, device=device)
    if ablation in ('no_edge_weight', 'neither'):
        weights = torch.zeros_like(weights)
    return (torch.as_tensor(candidate.pairs, dtype=torch.long, device=device),
            weights,
            torch.as_tensor(candidate.labels.astype(np.float32), device=device))


def probabilities(model, graphs, x, t, candidate, window, device, first=0,
                  input_ablation='full'):
    idx = list(range(max(first, t - window + 1), t + 1))
    pairs, weights, _ = tensorize_candidates(candidate, device, input_ablation)
    with torch.no_grad():
        logits, _ = model([graphs[j] for j in idx], x, idx, pairs, weights)
    return logits.sigmoid().cpu().numpy()


def _write_json_atomic(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _clean_numbers(value):
    """Strict JSON support: replace undefined nan/inf metrics by null."""
    if isinstance(value, dict):
        return {k: _clean_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_numbers(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _save_checkpoint_atomic(path: Path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".checkpoint_", suffix=".pt", dir=path.parent)
    os.close(fd)
    try:
        torch.save(state, name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.remove(name)



def _compatible_saved_config(stored, requested):
    """Legacy full-input run compatibility; never relax other configuration checks.

    Before the matched-ablation extension, 'input_ablation' was absent from
    otherwise identical result/checkpoint configurations. Missing means 'full'
    ONLY when the newly requested configuration is also 'full'.
    """
    if not isinstance(stored, dict) or not isinstance(requested, dict):
        return False
    normalized = dict(stored)
    if "input_ablation" not in normalized and requested.get("input_ablation") == "full":
        normalized["input_ablation"] = "full"
    return normalized == requested


def train(dataset: Dataset, model_name="GCNGRU", seed=42, outdir=Path("results"),
          device="auto", epochs=80, patience=15, batches_per_epoch=8,
          hidden=64, window=12, lr=1e-3, kl_weight=0.01, recon_weight=0.1,
          train_candidate_cap=4096, protocol_seed=12345,
          feature_mode="history_phase", history=12, universe="static_all", resume="auto",
          backend="independent", pretrain_epochs=40, input_ablation='full'):
    validate_ablation(input_ablation)
    if backend == 'paper_port':
        if input_ablation != 'full':
            raise ValueError('Paper-objective port ablations not implemented')
        from .train_paper import run_one
        return run_one(dataset, model_name=model_name, seed=seed, outdir=outdir,
                       device=device, epochs=epochs, patience=patience,
                       batches_per_epoch=batches_per_epoch, hidden=hidden,
                       window=window, lr=lr, train_candidate_cap=train_candidate_cap,
                       protocol_seed=protocol_seed, feature_mode=feature_mode,
                       history=history, universe=universe, resume=resume,
                       pretrain_epochs=pretrain_epochs)
    # True chronological indexing; source t=23 scores E_24, not E_23.
    if model_name not in ALL_MODELS:
        raise ValueError(model_name)
    if dataset.steps != 36:
        raise ValueError("Expected 36 snapshots: source/target protocol is fixed")
    if dataset.network_mode in ('original', 'causal', 'hybrid') and dataset.protocol_id != PROTOCOL_ID:
        raise ValueError('Prepared network does not have the cycle-held-out protocol ID; regenerate using the new prepare job')
    if not 1 <= window <= 35 or epochs < 1 or patience < 1 or batches_per_epoch < 1 or history < 1:
        raise ValueError("Invalid training/window settings")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device(device)
    outdir = Path(outdir)
    final = outdir / "result.json"
    outdir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    input_x = features_for_protocol(dataset, feature_mode, history=history, train_end=TRAIN_END)
    x = torch.tensor(input_x, dtype=torch.float32, device=device)
    graphs = graph_inputs(dataset, device, input_ablation)
    # Train on targets entirely inside cycle 1, select on targets in cycle 2,
    # and test only on targets in cycle 3. Never start model history before t=2.
    first = FIRST_SOURCE
    train_sources = list(TRAIN_SOURCES)
    training = {t: build(dataset, t, protocol_seed=protocol_seed, cap=train_candidate_cap, universe=universe)
                for t in train_sources}
    val = {t: build(dataset, t, protocol_seed=protocol_seed, universe=universe) for t in VAL_SOURCES}
    test = {t: build(dataset, t, protocol_seed=protocol_seed, universe=universe) for t in TEST_SOURCES}
    viable_sources = [t for t,c in training.items() if 0 < int(c.labels.sum()) < len(c.labels)]
    if not viable_sources:
        raise ValueError(f"{dataset.name}/{dataset.network_mode}: no viable within-cycle-1 training transitions")
    if backend == 'author':
        from .reference_backends import author_provenance
        provenance = author_provenance(model_name)
    elif backend == 'independent':
        provenance = {'backend': 'independent', 'model_source': 'temporalnet_custom',
                      'revision': IMPLEMENTATION_VERSION}
    else:
        raise ValueError(f'Unsupported backend: {backend}')
    model = LinkModel(model_name, hidden=hidden, in_dim=x.shape[-1], kl_weight=kl_weight,
                      recon_weight=recon_weight, backend=backend).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    params = {"epochs": epochs, "patience": patience, "batches_per_epoch": batches_per_epoch,
              "hidden": hidden, "window": window, "lr": lr, "kl_weight": kl_weight, "recon_weight": recon_weight,
              "train_candidate_cap": train_candidate_cap, "protocol_seed": protocol_seed,
              "features": feature_mode, "history": history, "universe": universe,
              "source_sha256": dataset.source_hash, "network_mode": dataset.network_mode,
              "first_train_source": first, "protocol_id": PROTOCOL_ID,
              "normalization_end": TRAIN_END, "implementation": IMPLEMENTATION_VERSION,
              "model_backend": provenance, "input_ablation": input_ablation}
    if final.exists():
        existing=json.loads(final.read_text())
        if (existing.get("source_sha256") != dataset.source_hash or
            existing.get("network_mode") != dataset.network_mode or
            existing.get("implementation") != IMPLEMENTATION_VERSION or
            not _compatible_saved_config(existing.get("config"), params) or existing.get("model") != model_name or
            existing.get("seed") != seed):
            raise ValueError(f"Incompatible old result at {final}: choose another --out")
        print(f"Already complete and version-matched: {final}")
        return existing
    ckpt = outdir / "best.pt"
    last = outdir / "last.pt"
    best_ap, best_epoch, bad, start_epoch = -float("inf"), -1, 0, 0
    if resume not in ("auto", "never", "require"):
        raise ValueError("resume must be auto, never or require")
    if resume == "require" and not last.exists():
        raise FileNotFoundError(f"No restart checkpoint found at {last}")
    will_resume = last.exists() and resume != "never"
    if will_resume:
        state = torch.load(last, map_location=device, weights_only=False)
        if not _compatible_saved_config(state["config"], params) or state["model"] != model_name or state["seed"] != seed:
            raise ValueError("Resume configuration does not match checkpoint")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        torch.set_rng_state(state["rng_cpu"].cpu())
        if device.type == "cuda" and state["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        best_ap, best_epoch, bad = state["best_ap"], state["best_epoch"], state["bad"]
        start_epoch = state["epoch"] + 1
    log_file = outdir / "history.csv"
    if not will_resume or not log_file.exists():
        with log_file.open("w", newline="") as f:
            csv.writer(f).writerow(["epoch", "mean_train_loss", "mean_val_AP", "best_val_AP"])
    print(f"Training {dataset.name}/{model_name}/seed{seed} on {device} from epoch {start_epoch}", flush=True)
    # A requeued job may have reached patience but died during final evaluation.
    # Keep the selected best checkpoint, and finish reporting without extra epochs.
    if bad >= patience:
        print(f"Early stopping already reached at epoch {start_epoch - 1}; finalizing", flush=True)
    for epoch in range(start_epoch, epochs) if bad < patience else ():
        model.train()
        rng = np.random.default_rng(seed * 1000003 + epoch)
        sampled = rng.choice(viable_sources, size=batches_per_epoch, replace=True)
        losses = []
        for t0 in sampled:
            t = int(t0)
            candidate = training[t]
            if candidate.labels.sum() == 0 or candidate.labels.sum() == len(candidate.labels):
                continue
            idx = list(range(max(first, t - window + 1), t + 1))
            pairs, weights, labels = tensorize_candidates(candidate, device, input_ablation)
            optimizer.zero_grad(set_to_none=True)
            logits, kl = model([graphs[j] for j in idx], x, idx, pairs, weights)
            loss = F.binary_cross_entropy_with_logits(logits, labels) + kl
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss for {dataset.name} at t={t}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        model.eval()
        validation_scores = [probabilities(model, graphs, x, t, val[t], window, device, first, input_ablation)
                             for t in VAL_SOURCES]
        val_aps = [average_precision(val[t].labels, p) for t, p in zip(VAL_SOURCES, validation_scores)]
        mean_ap = float(np.nanmean(val_aps)) if np.isfinite(val_aps).any() else -float("inf")
        if mean_ap > best_ap + 1e-6:
            best_ap, best_epoch, bad = mean_ap, epoch, 0
            _save_checkpoint_atomic(ckpt, {"model_state": model.state_dict(), "epoch": epoch,
                        "val_AP": best_ap, "config": params})
        else:
            bad += 1
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        with log_file.open("a", newline="") as f:
            csv.writer(f).writerow([epoch, mean_loss, mean_ap, best_ap])
        _save_checkpoint_atomic(last, {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch, "config": params, "model": model_name, "seed": seed,
                    "best_ap": best_ap, "best_epoch": best_epoch, "bad": bad,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None})
        print(f"epoch {epoch:03d} loss={mean_loss:.4f} val_AP={mean_ap:.4f} best={best_ap:.4f}", flush=True)
        if bad >= patience:
            print(f"Early stopped after {epoch+1} epochs", flush=True)
            break
    if not ckpt.exists():
        raise RuntimeError("No viable checkpoint saved: check positive candidate counts")
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    model.eval()
    validation_scores = {t: probabilities(model, graphs, x, t, val[t], window, device, first, input_ablation)
                         for t in VAL_SOURCES}
    threshold = select_threshold([val[t].labels for t in VAL_SOURCES],
                                 [validation_scores[t] for t in VAL_SOURCES])
    test_steps = [summarize_step(t, test[t], probabilities(model, graphs, x, t, test[t], window, device, first, input_ablation), threshold)
                  for t in TEST_SOURCES]
    result = {"dataset": dataset.name, "model": model_name, "seed": seed,
              "source_sha256": dataset.source_hash,
              "network_mode": dataset.network_mode,
              "implementation": IMPLEMENTATION_VERSION,
              "model_backend": provenance, "input_ablation": input_ablation,
              "protocol": {"id": PROTOCOL_ID, "train_source_t": [min(TRAIN_SOURCES), max(TRAIN_SOURCES)],
                           "validation_source_t": [min(VAL_SOURCES), max(VAL_SOURCES)],
                           "test_source_t": [min(TEST_SOURCES), max(TEST_SOURCES)],
                           "train_target_t": [3, 11], "validation_target_t": [12, 23],
                           "test_target_t": [24, 35], "normalization_t": [0, TRAIN_END],
                           "candidate_rule": universe, "snapshot_mapping": "identity",
                           "test_mode": "rolling_one_step_ahead"},
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "threshold": threshold, "best_epoch": best_epoch,
              "best_validation_AP": best_ap, "config": params, "device": str(device),
              "environment": python_environment(), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "steps": test_steps, "summary": aggregate_steps(test_steps)}
    _write_json_atomic(final, _clean_numbers(result))
    print(f"COMPLETE {dataset.name}/{model_name}/seed{seed}: test mean AP={result['summary']['mean_AP']:.4f}", flush=True)
    return result
