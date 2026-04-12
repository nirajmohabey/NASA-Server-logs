"""
Anomaly detectors with StandardScaler and unified high-is-anomalous scores.

`anomaly_score` is higher for more anomalous points (for ranking / thresholds).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


@dataclass
class FittedDetectorBundle:
    scaler: StandardScaler
    models: dict[str, Any] = field(default_factory=dict)
    train_rows_used: dict[str, int] = field(default_factory=dict)


def _subsample_indices(n: int, max_samples: int | None, rng: np.random.Generator) -> np.ndarray:
    if max_samples is None or max_samples >= n:
        return np.arange(n)
    return rng.choice(n, size=max_samples, replace=False)


def fit_detectors(
    X_train: np.ndarray,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    seed: int,
) -> FittedDetectorBundle:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    bundle = FittedDetectorBundle(scaler=scaler)
    n = X_scaled.shape[0]
    mcfg = cfg.get("models", {})

    if mcfg.get("isolation_forest", {}).get("enabled", True):
        p = mcfg["isolation_forest"]
        model = IsolationForest(
            n_estimators=int(p.get("n_estimators", 200)),
            max_samples=p.get("max_samples", "auto"),
            contamination=float(p.get("contamination", 0.02)),
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_scaled)
        bundle.models["isolation_forest"] = model
        bundle.train_rows_used["isolation_forest"] = n

    if mcfg.get("lof", {}).get("enabled", False):
        p = mcfg["lof"]
        max_s = p.get("max_train_samples", None)
        max_s = int(max_s) if max_s is not None else None
        idx = _subsample_indices(n, max_s, rng)
        X_sub = X_scaled[idx]
        model = LocalOutlierFactor(
            n_neighbors=int(p.get("n_neighbors", 35)),
            novelty=bool(p.get("novelty", True)),
            n_jobs=-1,
        )
        model.fit(X_sub)
        bundle.models["lof"] = model
        bundle.train_rows_used["lof"] = len(idx)

    if mcfg.get("ocsvm", {}).get("enabled", False):
        p = mcfg["ocsvm"]
        max_s = p.get("max_train_samples", None)
        max_s = int(max_s) if max_s is not None else None
        idx = _subsample_indices(n, max_s, rng)
        X_sub = X_scaled[idx]
        model = OneClassSVM(
            kernel=str(p.get("kernel", "rbf")),
            nu=float(p.get("nu", 0.05)),
            gamma=p.get("gamma", "scale"),
        )
        model.fit(X_sub)
        bundle.models["ocsvm"] = model
        bundle.train_rows_used["ocsvm"] = len(idx)

    return bundle


def score_isolation_forest(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    # sklearn: higher decision_function => more normal
    return -model.decision_function(X).astype(np.float64)


def score_lof(model: LocalOutlierFactor, X: np.ndarray) -> np.ndarray:
    # novelty LOF: higher score_samples => more normal / less outlying
    return (-model.score_samples(X)).astype(np.float64)


def score_ocsvm(model: OneClassSVM, X: np.ndarray) -> np.ndarray:
    # decision_function positive => inlier
    return (-model.decision_function(X)).ravel().astype(np.float64)


def score_all(bundle: FittedDetectorBundle, X: np.ndarray) -> dict[str, np.ndarray]:
    Xs = bundle.scaler.transform(X)
    out: dict[str, np.ndarray] = {}
    if "isolation_forest" in bundle.models:
        out["isolation_forest"] = score_isolation_forest(bundle.models["isolation_forest"], Xs)
    if "lof" in bundle.models:
        out["lof"] = score_lof(bundle.models["lof"], Xs)
    if "ocsvm" in bundle.models:
        out["ocsvm"] = score_ocsvm(bundle.models["ocsvm"], Xs)
    return out
