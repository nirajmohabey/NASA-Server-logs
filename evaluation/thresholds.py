"""Threshold sweeps using train score percentiles as operating points."""

from __future__ import annotations

from typing import Any

import numpy as np

from evaluation.metrics import binary_metrics


def sweep_percentile_thresholds(
    y_true_eval: np.ndarray,
    score_eval: np.ndarray,
    score_train: np.ndarray,
    percentiles: list[float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in percentiles:
        t = float(np.percentile(score_train, p))
        m = binary_metrics(y_true_eval, score_eval, t)
        m["train_percentile"] = float(p)
        rows.append(m)
    return rows


def pick_threshold_from_percentile(score_train: np.ndarray, percentile: float) -> float:
    return float(np.percentile(score_train, percentile))
