"""Temporal signatures useful for interpreting alternating AP in the manuscript."""
from __future__ import annotations
import numpy as np
from .data import Dataset


def edge_lag_jaccard(dataset: Dataset, lags=(1, 2, 3, 6, 12, 24)):
    rows = []
    for lag in lags:
        if lag >= dataset.steps:
            continue
        scores = []
        for t in range(lag, dataset.steps):
            left, right = dataset.edges[t - lag].keys(), dataset.edges[t].keys()
            both, either = len(left & right), len(left | right)
            scores.append(float(both / either) if either else float("nan"))
        valid = [s for s in scores if np.isfinite(s)]
        rows.append({"lag": lag, "mean_edge_jaccard": float(np.mean(valid)) if valid else float("nan"),
                     "transitions": len(valid)})
    return rows
