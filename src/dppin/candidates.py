"""Leakage-auditable deterministic candidate construction for t -> t+1."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from .data import Dataset

@dataclass
class Candidates:
    pairs: np.ndarray       # shape [M,2], sorted u<v
    labels: np.ndarray      # label determined ONLY by edge existence at t+1
    weights: np.ndarray     # weight at t, or zero when absent
    is_current: np.ndarray  # true if active at t
    is_historical: np.ndarray
    covered_positives: int
    total_next_edges: int
    random_negatives: int

    @property
    def coverage(self):
        return self.covered_positives / self.total_next_edges if self.total_next_edges else float("nan")

    @property
    def prevalence(self):
        return float(self.labels.mean()) if len(self.labels) else float("nan")


def stable_seed(dataset_name: str, t: int, protocol_seed: int = 12345) -> int:
    key = f"{dataset_name}|{t}|{protocol_seed}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def build(dataset: Dataset, t: int, min_negative_ratio: float = 1.0,
          protocol_seed: int = 12345, cap: int | None = None,
          universe: str = "historical") -> Candidates:
    """Et union past-seen-inactive; optionally add sampled true negatives.

    Note: excluding t+1 positives while augmenting negatives makes this a
    sampled-label benchmark, not a deployable candidate generator. We report
    coverage separately and never access t+1 when computing model features.
    """
    if not 0 <= t < dataset.steps - 1:
        raise IndexError(f"Invalid one-step-ahead source time {t}")
    n = dataset.n
    current = dataset.inputs[t]          # what the model may read at t (weights, history)
    future = dataset.edges[t + 1]        # target graph
    seen = set().union(*(set(snapshot) for snapshot in dataset.inputs[:t + 1]))
    if universe == "historical":
        keys = set(seen)
    elif universe == "static_all":
        if dataset.static_keys is None:
            raise ValueError("static_all requires prepared static PPI edges")
        keys = set(map(int, dataset.static_keys))
        if not set(seen).issubset(keys):
            raise ValueError("Historical edges absent from static PPI")
    else:
        raise ValueError(f"Unknown candidate universe {universe}")
    true_pos = len(keys & future.keys())
    pos_count = true_pos
    neg_count = len(keys) - pos_count
    # Keep the original augmented protocol optional; no extras in static_all.
    target_neg = int(np.ceil(min_negative_ratio * pos_count)) if universe == "historical" else 0
    needed = max(0, target_neg - neg_count)
    rng = np.random.default_rng(stable_seed(dataset.name, t, protocol_seed))
    added = 0
    tries = 0
    # uniform among pairs by rejection; suitable for sparse biological networks
    while added < needed:
        if tries > max(10000, needed * 1000):
            raise RuntimeError("Insufficient complement edges for negative augmentation")
        u, v = sorted(rng.choice(n, size=2, replace=False).tolist())
        k = u * n + v
        tries += 1
        if k not in keys and k not in future:
            keys.add(k)
            added += 1
    ordered = np.fromiter(sorted(keys), dtype=np.int64)
    labels = np.fromiter((int(k in future) for k in ordered), dtype=np.int8)
    curr = np.fromiter((k in current for k in ordered), dtype=np.bool_)
    historical = np.fromiter((k in seen and k not in current for k in ordered), dtype=np.bool_)
    weights = np.fromiter((current.get(k, 0.) for k in ordered), dtype=np.float32)
    if cap is not None and len(ordered) > cap:
        if cap < 2:
            raise ValueError("cap must be >= 2")
        positives = np.flatnonzero(labels)
        negatives = np.flatnonzero(~labels.astype(bool))
        # Aim to retain a balanced training task, never manipulate validation/test.
        max_pos = min(len(positives), cap // 2 if len(negatives) else cap)
        keep_pos = rng.choice(positives, size=max_pos, replace=False) if len(positives) > max_pos else positives
        remaining = cap - len(keep_pos)
        keep_neg = rng.choice(negatives, size=min(len(negatives), remaining), replace=False)
        keep = np.sort(np.concatenate((keep_pos, keep_neg)))
        ordered, labels, curr, historical, weights = (a[keep] for a in (ordered, labels, curr, historical, weights))
    pairs = np.stack((ordered // n, ordered % n), axis=1).astype(np.int64)
    return Candidates(pairs, labels, weights, curr, historical, true_pos, len(future), added)
