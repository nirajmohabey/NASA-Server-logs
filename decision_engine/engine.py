"""Map continuous anomaly scores to operational decisions."""

from __future__ import annotations

import numpy as np


def apply_decisions(scores: np.ndarray, threshold_investigate: float, threshold_alert: float) -> np.ndarray:
    """
    Returns string labels: ignore | investigate | alert
    Alert wins over investigate when both could apply.
    """
    s = np.asarray(scores, dtype=np.float64)
    if threshold_alert < threshold_investigate:
        # Defensive: swap if misconfigured so alert is stricter (higher score)
        threshold_alert, threshold_investigate = threshold_investigate, threshold_alert

    decisions = np.full(s.shape[0], "ignore", dtype=object)
    decisions[s >= threshold_investigate] = "investigate"
    decisions[s >= threshold_alert] = "alert"
    return decisions


def summarize_decisions(decisions: np.ndarray) -> dict[str, int]:
    d = np.asarray(decisions)
    _, counts = np.unique(d, return_counts=True)
    keys = np.unique(d)
    return {str(k): int(v) for k, v in zip(keys, counts)}
