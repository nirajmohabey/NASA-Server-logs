"""End-to-end pipeline: load → split → inject → features → train → evaluate → decide → export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from decision_engine.engine import apply_decisions, summarize_decisions
from evaluation.inject import inject_anomalies
from evaluation.metrics import binary_metrics, score_distribution_stats
from evaluation.thresholds import pick_threshold_from_percentile, sweep_percentile_thresholds
from models.detector import fit_detectors, score_all
from pipeline.features import (
    add_basic_features,
    add_calendar_features,
    add_endpoint_features,
    add_rolling_host_features,
    add_same_host_minute_index,
    build_feature_matrix,
    build_train_endpoint_stats,
)
from pipeline.load_data import load_all_logs
from pipeline.preprocess import preprocess


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ensure_dirs(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)


def rolling_windows(cfg: dict[str, Any]) -> list[str]:
    return list(cfg.get("features", {}).get("rolling_windows", ["5min", "1h"]))


def engineer_all_features(timeline: pd.DataFrame, train_raw: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    stats = build_train_endpoint_stats(train_raw)
    feat_cfg = cfg.get("features", {})
    df = add_basic_features(add_calendar_features(timeline))
    df = add_endpoint_features(df, stats, int(feat_cfg.get("rare_endpoint_max_count", 3)))
    df = add_same_host_minute_index(df)
    df = add_rolling_host_features(df, rolling_windows(cfg))
    return df


def partition_masks(timeline: pd.DataFrame, featured: pd.DataFrame):
    metadata = ["_split", "ground_truth_anomaly"]
    original = timeline.set_index("_row_id", verify_integrity=True)[metadata]
    transformed = featured.set_index("_row_id", verify_integrity=True)[metadata]
    if len(original) != len(transformed) or not transformed.equals(original.reindex(transformed.index)):
        raise ValueError("Feature processing changed partition membership or labels")
    train = featured["_split"].eq("train")
    scored = featured["_split"].eq("eval")
    if not (train ^ scored).all() or featured.loc[train, "ground_truth_anomaly"].ne(0).any():
        raise ValueError("Invalid training or scoring partition")
    return train, scored


def run_pipeline(config_path: str | Path, *, evaluate: bool = False) -> None:
    cfg_path = Path(config_path)
    cfg = load_config(cfg_path)
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    paths = cfg.get("paths", {})
    data_folder = Path(paths.get("data_folder", "data"))
    outputs_dir = Path(paths.get("outputs_dir", "outputs"))
    if evaluate:
        outputs_dir = outputs_dir / "evaluation"
    _ensure_dirs(outputs_dir)

    limits = {"max_rows_per_file", "max_total_rows", "max_bytes_per_file", "max_total_bytes"}

    print("Loading logs...")
    raw = load_all_logs(data_folder, **{k: v for k, v in cfg.get("data", {}).items() if k in limits and v is not None})
    df = preprocess(raw)
    df = df.sort_values("datetime").reset_index(drop=True)

    n = len(df)
    if n < 10:
        raise ValueError("Not enough rows to split train/eval; load more data or reduce filtering.")

    frac = float(cfg.get("data", {}).get("train_time_fraction", 0.75))
    cut = max(1, min(n - 1, int(n * frac)))
    train_raw = df.iloc[:cut].copy()
    eval_raw = df.iloc[cut:].copy()

    print(f"Timeline split: train={len(train_raw):,} eval_base={len(eval_raw):,}")

    if evaluate:
        eval_timeline, y_inject = inject_anomalies(eval_raw, cfg.get("injection", {}), rng)
        if not y_inject.any():
            raise ValueError("Evaluation requires synthetic examples. Enable injection or omit --evaluate.")
    else:
        eval_timeline = eval_raw.assign(ground_truth_anomaly=np.int8(0))

    train_raw = train_raw.copy()
    train_raw["_split"] = "train"
    train_raw["ground_truth_anomaly"] = np.int8(0)

    eval_timeline = eval_timeline.copy()
    eval_timeline["_split"] = "eval"

    timeline = pd.concat([train_raw, eval_timeline], ignore_index=True)
    timeline = timeline.sort_values("datetime", kind="stable").reset_index(drop=True)
    timeline["_row_id"] = np.arange(len(timeline))

    print("Feature engineering (rolling windows can take several minutes on full NASA logs)...")
    featured = engineer_all_features(timeline, train_raw.drop(columns=["_split", "ground_truth_anomaly"], errors="ignore"), cfg)
    train_mask, eval_mask = partition_masks(timeline, featured)

    X_df, feature_cols = build_feature_matrix(featured, rolling_windows(cfg))
    X_train = X_df.loc[train_mask].to_numpy(dtype=np.float64)
    X_eval = X_df.loc[eval_mask].to_numpy(dtype=np.float64)

    y_true_eval = featured.loc[eval_mask, "ground_truth_anomaly"].to_numpy(dtype=np.int8)

    print("Fitting scaler and models...")
    bundle = fit_detectors(X_train, cfg, rng, seed=seed)

    print("Scoring train/eval...")
    scores_train = score_all(bundle, X_train)
    scores_eval = score_all(bundle, X_eval)

    primary = str(cfg.get("evaluation", {}).get("primary_model", "isolation_forest"))
    if primary not in scores_eval:
        primary = next(iter(scores_eval))

    s_tr = scores_train[primary]
    s_ev = scores_eval[primary]

    de = cfg.get("decision_engine", {})
    p_inv = float(de.get("train_percentile_investigate", 94))
    p_alt = float(de.get("train_percentile_alert", 98))
    t_inv = pick_threshold_from_percentile(s_tr, p_inv)
    t_alt = pick_threshold_from_percentile(s_tr, p_alt)

    decisions = apply_decisions(s_ev, t_inv, t_alt)
    dec_counts = summarize_decisions(decisions)

    eval_meta = featured.loc[eval_mask, ["_row_id", "datetime", "host", "url", "response", "bytes", "ground_truth_anomaly"]].reset_index(
        drop=True
    )

    out_scores = eval_meta.copy()
    for name, arr in scores_eval.items():
        out_scores[f"anomaly_score_{name}"] = arr
    out_scores["anomaly_score_primary"] = s_ev
    out_scores["primary_model"] = primary
    out_scores["decision"] = decisions

    scores_csv = outputs_dir / "anomaly_scores.csv"
    print(f"Writing {scores_csv} ...")
    if not evaluate:
        out_scores["ground_truth_anomaly"] = None
    out_scores.to_csv(scores_csv, index=False)

    n_injected_eval = int(y_true_eval.sum())

    # Alerts / spike summary
    top_n = min(50, len(s_ev))
    top_order = np.argsort(-s_ev)[:top_n]

    hourly = (
        out_scores.assign(hour_bucket=out_scores["datetime"].dt.floor("h"))
        .loc[out_scores["decision"].eq("alert")]
        .groupby("hour_bucket")
        .size()
    )
    hourly_dict = {str(k): int(v) for k, v in hourly.items()} if len(hourly) else {}

    alerts_summary = {
        "thresholds": {
            "train_percentile_investigate": p_inv,
            "train_percentile_alert": p_alt,
            "score_at_investigate": t_inv,
            "score_at_alert": t_alt,
            "primary_model": primary,
        },
        "decision_counts": dec_counts,
        "alert_row_count": int((decisions == "alert").sum()),
        "investigate_row_count": int((decisions == "investigate").sum()),
        "ignore_row_count": int((decisions == "ignore").sum()),
        "top_anomalies": [
            {
                "rank": i + 1,
                "datetime": str(out_scores.loc[j, "datetime"]),
                "host": str(out_scores.loc[j, "host"]),
                "url": str(out_scores.loc[j, "url"])[:200],
                "response": int(out_scores.loc[j, "response"]),
                "anomaly_score_primary": float(s_ev[j]),
                "decision": str(out_scores.loc[j, "decision"]),
                "ground_truth_anomaly": int(out_scores.loc[j, "ground_truth_anomaly"]) if evaluate else None,
            }
            for i, j in enumerate(top_order)
        ],
        "alerts_by_hour": hourly_dict,
        "injected_anomalies_in_eval": n_injected_eval,
    }
    with open(outputs_dir / "alerts_summary.json", "w", encoding="utf-8") as f:
        json.dump(alerts_summary, f, indent=2)

    if not evaluate:
        return
    pct_grid = list(cfg.get("evaluation", {}).get("threshold_percentiles", [95, 97, 99]))
    sweep_rows = sweep_percentile_thresholds(y_true_eval, s_ev, s_tr, pct_grid)
    metrics_at_investigate = binary_metrics(y_true_eval, s_ev, t_inv)
    metrics_at_alert = binary_metrics(y_true_eval, s_ev, t_alt)
    eval_report = {
        "seed": seed,
        "assumptions": [
            "Train period is an early time slice of logs; eval is later time plus injected anomalies.",
            "Endpoint rarity statistics are computed only from the train slice to avoid leakage from eval URLs.",
            "Injected rows are synthetic but labeled; metrics are supervised only for those labels.",
            "PRF at 'investigate' threshold counts positives as score>=t_investigate (any flag sent to triage).",
        ],
        "data": {
            "train_rows": int(train_mask.sum()),
            "eval_rows": int(eval_mask.sum()),
            "feature_columns": feature_cols,
            "models_fitted": list(bundle.models.keys()),
            "train_rows_used_per_model": bundle.train_rows_used,
        },
        "injection": cfg.get("injection", {}),
        "score_distribution_train_primary": score_distribution_stats(s_tr),
        "score_distribution_eval_primary": score_distribution_stats(s_ev),
        "metrics_primary_at_investigate_threshold": metrics_at_investigate,
        "metrics_primary_at_alert_threshold": metrics_at_alert,
        "threshold_sensitivity_primary": sweep_rows,
        "per_model_eval_stats": {
            name: score_distribution_stats(scores_eval[name]) for name in scores_eval
        },
    }
    with open(outputs_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2)

    print("\nDone.")
    print(f"  anomaly_scores.csv          -> {scores_csv}")
    print(f"  alerts_summary.json         -> {outputs_dir / 'alerts_summary.json'}")
    print(f"  evaluation_report.json      -> {outputs_dir / 'evaluation_report.json'}")
    print("\nPrimary model:", primary)
    print("Metrics @ investigate threshold (flag if score >= t_inv):", {k: metrics_at_investigate[k] for k in ("precision", "recall", "f1")})
    print("Metrics @ alert threshold (flag if score >= t_alt):", {k: metrics_at_alert[k] for k in ("precision", "recall", "f1")})


if __name__ == "__main__":
    run_pipeline(Path("configs/default.yaml"))
