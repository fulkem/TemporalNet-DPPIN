"""Fixed candidate evaluation, validation-only threshold fitting, transition metrics."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score


def average_precision(y, score):
    if not np.any(y):
        return float("nan")
    return float(average_precision_score(y, score))


def select_threshold(y, probabilities):
    y = np.concatenate(y).astype(int)
    p = np.concatenate(probabilities)
    if len(y) == 0:
        raise ValueError("Empty validation labels")
    grid = np.linspace(0.01, 0.99, 99)
    scores = [f1_score(y, p >= threshold, zero_division=0) for threshold in grid]
    return float(grid[int(np.argmax(scores))])


def summarize_step(t, candidate, probability, threshold):
    y = candidate.labels.astype(int)
    prediction = (np.asarray(probability) >= threshold).astype(int)
    pos = y == 1
    persistent = pos & candidate.is_current
    reappeared = pos & candidate.is_historical
    def subset_recall(mask):
        return float(prediction[mask].mean()) if mask.sum() else float("nan")
    return {"source_t": int(t), "target_t": int(t+1),
            "n_candidates": int(len(y)), "positives": int(pos.sum()),
            "negatives": int((~pos).sum()), "prevalence": candidate.prevalence,
            "AP": average_precision(y, probability),
            "AUROC": float(roc_auc_score(y,probability)) if len(np.unique(y))==2 else float("nan"),
            "random_AP": candidate.prevalence,
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)),
            "F1": float(f1_score(y, prediction, zero_division=0)),
            "MCC": float(matthews_corrcoef(y, prediction)),
            "coverage": candidate.coverage,
            "n_next_edges": candidate.total_next_edges,
            "n_next_edges_covered": candidate.covered_positives,
            "n_novel_edges_missed": int(candidate.total_next_edges - candidate.covered_positives),
            "n_random_negatives_added": candidate.random_negatives,
            "recall_persistent": subset_recall(persistent),
            "recall_reappeared": subset_recall(reappeared)}


def aggregate_steps(rows):
    keys = ("AP", "AUROC", "random_AP", "precision", "recall", "F1", "MCC", "coverage",
            "recall_persistent", "recall_reappeared")
    summary = {}
    for key in keys:
        values = np.asarray([r[key] for r in rows], dtype=float)
        finite = values[np.isfinite(values)]
        summary[f"mean_{key}"] = float(finite.mean()) if len(finite) else float("nan")
    summary["AP_lift"] = (summary["mean_AP"] / summary["mean_random_AP"]
                          if summary["mean_random_AP"] > 0 else float("nan"))
    return summary
