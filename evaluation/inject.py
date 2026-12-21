"""
Controlled synthetic anomaly injection for evaluation.

Injected rows have `ground_truth_anomaly == 1`; original rows `0`.
Reproducibility: pass a seeded `numpy.random.Generator`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _target_inject_count(n_eval: int, cfg: dict) -> int:
    rate = float(cfg.get("anomaly_rate_vs_eval", 0.0))
    min_per = int(cfg.get("min_per_type", 0))
    types_on = sum(1 for v in cfg.get("types", {}).values() if v)
    floor = min_per * max(types_on, 1)
    limit = min(2_000, max(0, int(cfg.get("max_generated_rows", 2_000))))
    return min(limit, max(floor, int(round(rate * n_eval))))


def inject_anomalies(
    eval_df: pd.DataFrame,
    cfg: dict,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Returns (combined_eval_df, y_true) where y_true[i]==1 iff row i is injected.
    """
    eval_df = eval_df.copy().reset_index(drop=True)
    n_eval = len(eval_df)

    if not cfg.get("enabled", False) or n_eval == 0:
        out = eval_df.copy()
        out["ground_truth_anomaly"] = np.int8(0)
        return out, np.zeros(len(out), dtype=np.int8)

    types_cfg = cfg.get("types", {})
    active = [k for k, v in types_cfg.items() if v]
    if not active:
        out = eval_df.copy()
        out["ground_truth_anomaly"] = np.int8(0)
        return out, np.zeros(len(out), dtype=np.int8)

    total_inject = _target_inject_count(n_eval, cfg)
    base, rem = divmod(total_inject, len(active))
    counts = {name: base for name in active}
    for i, name in enumerate(active):
        if i < rem:
            counts[name] += 1

    parts: list[pd.DataFrame] = []
    if counts.get("volume_spike", 0) > 0:
        parts.append(_inject_volume_spikes(eval_df, counts["volume_spike"], rng))
    if counts.get("rare_status", 0) > 0:
        parts.append(_inject_rare_status(eval_df, counts["rare_status"], rng))
    if counts.get("abnormal_url", 0) > 0:
        parts.append(_inject_abnormal_urls(eval_df, counts["abnormal_url"], rng))
    if counts.get("timing_burst", 0) > 0:
        parts.append(_inject_timing_bursts(eval_df, counts["timing_burst"], rng))

    if not parts:
        out = eval_df.copy()
        out["ground_truth_anomaly"] = np.int8(0)
        return out, np.zeros(len(out), dtype=np.int8)

    synthetic = pd.concat(parts, ignore_index=True)
    synthetic["ground_truth_anomaly"] = np.int8(1)

    base = eval_df.copy()
    base["ground_truth_anomaly"] = np.int8(0)

    combined = pd.concat([base, synthetic], ignore_index=True)
    combined = combined.sort_values("datetime").reset_index(drop=True)
    y_true = combined["ground_truth_anomaly"].to_numpy(dtype=np.int8)
    return combined, y_true


def _sample_hosts(df: pd.DataFrame, k: int, rng: np.random.Generator) -> np.ndarray:
    hosts = df["host"].astype(str).unique()
    if len(hosts) == 0:
        return np.array([])
    return rng.choice(hosts, size=min(k, len(hosts)), replace=False)


def _inject_volume_spikes(eval_df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0 or eval_df.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    groups = eval_df.groupby(eval_df["host"].astype(str), sort=False).indices
    count = min(len(groups), 50, max(1, len(eval_df) // 500))
    hosts = rng.choice(list(groups), size=count, replace=False)
    for i in range(n):
        h = str(hosts[i % len(hosts)])
        pool = groups[h]
        template = eval_df.iloc[rng.choice(pool)].to_dict()
        t0 = pd.Timestamp(template["datetime"])
        r = dict(template)
        r["datetime"] = t0 + pd.Timedelta(milliseconds=int(rng.integers(0, 500)))
        r["time"] = int(pd.Timestamp(r["datetime"]).timestamp())
        r["method"] = "GET"
        r["response"] = 200
        r["bytes"] = int(template.get("bytes", 0) or 0)
        rows.append(r)
    return pd.DataFrame(rows)


def _inject_rare_status(eval_df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0 or eval_df.empty:
        return pd.DataFrame()
    idx = rng.choice(len(eval_df), size=min(n, len(eval_df)), replace=False)
    rare_codes = np.array([418, 501, 502, 503, 511])
    out = eval_df.iloc[idx].copy()
    out["response"] = rng.choice(rare_codes, size=len(out))
    out["bytes"] = rng.integers(0, 5000, size=len(out))
    return out.reset_index(drop=True)


def _inject_abnormal_urls(eval_df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0 or eval_df.empty:
        return pd.DataFrame()
    idx = rng.choice(len(eval_df), size=min(n, len(eval_df)), replace=False)
    out = eval_df.iloc[idx].copy().reset_index(drop=True)
    urls = []
    for _ in range(len(out)):
        noise = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz0123456789"), size=380, replace=True))
        urls.append(f"/exfil/{noise}/end")
    out["url"] = urls
    out["response"] = 404
    out["bytes"] = rng.integers(40, 900, size=len(out))
    return out


def _inject_timing_bursts(eval_df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0 or eval_df.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    hosts = _sample_hosts(eval_df, min(100, max(1, len(eval_df) // 200)), rng)
    t_anchor = eval_df["datetime"].iloc[int(rng.integers(0, len(eval_df)))]
    i = 0
    while len(rows) < n:
        h = str(hosts[i % len(hosts)])
        t0 = pd.Timestamp(t_anchor) + pd.Timedelta(seconds=int(i % 7))
        template = eval_df.iloc[int(rng.integers(0, len(eval_df)))].to_dict()
        r = dict(template)
        r["host"] = h
        r["datetime"] = t0 + pd.Timedelta(milliseconds=len(rows) * 3)
        r["time"] = int(pd.Timestamp(r["datetime"]).timestamp())
        r["method"] = "GET"
        r["url"] = "/burst/pixel.gif"
        r["response"] = 200
        r["bytes"] = int(rng.integers(0, 90))
        rows.append(r)
        i += 1
    return pd.DataFrame(rows[:n])
