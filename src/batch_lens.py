"""Padding contracts and the mathematical probe used by the batch audit."""

import numpy as np


def mask_layout(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a binary two-dimensional mask")
    last = []
    positions = np.maximum(mask.cumsum(axis=1) - 1, 0).astype(np.int64)
    for row in mask:
        occupied = np.flatnonzero(row)
        if not len(occupied):
            raise ValueError("Every input needs at least one real token")
        if len(occupied) != occupied[-1] - occupied[0] + 1:
            raise ValueError("Real tokens must form one contiguous run")
        if occupied[0] != 0 and occupied[-1] != len(row) - 1:
            raise ValueError("Padding must occur on one side only")
        last.append(int(occupied[-1]))
    return positions, np.array(last, dtype=np.int64)


def drift_summary(reference, scores):
    reference, scores = np.asarray(reference), np.asarray(scores)
    if reference.shape != scores.shape or not reference.size or not np.isfinite(reference).all() or not np.isfinite(scores).all():
        raise ValueError("Scores must have complete matching finite anchors")
    difference = np.abs(scores - reference)
    return {
        "n": int(difference.size),
        "mean": float(difference.mean()),
        "median": float(np.median(difference)),
        "p95": float(np.quantile(difference, 0.95)),
        "max": float(difference.max()),
        "flips": int(np.count_nonzero((scores > 0.5) != (reference > 0.5))),
    }


def primary_decision(baseline, corrected, unresolved=0):
    informative = baseline["mean"] >= 0.001
    conditions = {
        "baseline_drift_informative": informative,
        "corrected_mean_at_most_001": corrected["mean"] <= 0.01,
        "at_least_90_percent_mean_drift_reduction": corrected["mean"] <= 0.1 * baseline["mean"],
        "no_unresolved": unresolved == 0,
    }
    return {"conditions": conditions, "status": "passed" if all(conditions.values()) else "uninformative" if not informative else "missed"}
