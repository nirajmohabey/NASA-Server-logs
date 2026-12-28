"""Feature engineering for access logs with train/eval awareness."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _endpoint_key(url: pd.Series) -> pd.Series:
    return url.astype(str).str.slice(0, 240)


def build_train_endpoint_stats(train_df: pd.DataFrame) -> dict[str, Any]:
    keys = _endpoint_key(train_df["url"])
    counts = keys.value_counts()
    total = int(counts.sum())
    return {"endpoint_counts": counts, "total_requests_train": total}


def add_endpoint_features(df: pd.DataFrame, stats: dict[str, Any], rare_max_count: int) -> pd.DataFrame:
    out = df.copy()
    keys = _endpoint_key(out["url"])
    counts = stats["endpoint_counts"]
    c = keys.map(counts).fillna(0).astype(np.float64)
    out["endpoint_train_count"] = c
    out["endpoint_rarity_score"] = -np.log1p(c)
    out["is_rare_endpoint"] = (c <= rare_max_count).astype(np.int8)
    return out


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive these from the final timestamps. Injected rows copy a template, then move in time."""
    out = df.copy()
    out["hour"] = out["datetime"].dt.hour
    out["dayofweek"] = out["datetime"].dt.dayofweek
    out["month"] = out["datetime"].dt.month
    out["minute_bucket"] = out["datetime"].dt.floor("min")
    return out


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["url_length"] = out["url"].astype(str).str.len()
    out["response_class"] = (out["response"].astype(int) // 100).astype(np.int8)
    last = out["url"].astype(str).str.split("/").str[-1]
    out["is_file"] = last.str.contains(r"\.", regex=True).astype(np.int8)
    out["bytes"] = pd.to_numeric(out["bytes"], errors="coerce").fillna(0)
    out["log_bytes"] = np.log1p(out["bytes"].clip(lower=0))
    for code, name in [(200, "2xx"), (300, "3xx"), (400, "4xx"), (500, "5xx")]:
        out[f"is_{name}_class"] = (out["response_class"] * 100 == code).astype(np.int8)
    out["is_client_error"] = ((out["response"] >= 400) & (out["response"] < 500)).astype(np.int8)
    out["is_server_error"] = (out["response"] >= 500).astype(np.int8)
    return out


def add_same_host_minute_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["host", "minute_bucket", "datetime"]).copy()
    out["same_host_minute_seq"] = out.groupby(["host", "minute_bucket"], sort=False).cumcount() + 1
    return out


def window_suffix(window: str) -> str:
    """Column suffix for a rolling window, such as 10m for 10min."""
    return window.replace("min", "m").replace(" ", "")


def add_rolling_host_features(df: pd.DataFrame, windows: list[str]) -> pd.DataFrame:
    """
    Time-based rolling request counts and error-rate proxies per host.
    Expects columns: host, datetime, url, is_client_error.
    """
    out = df.sort_values(["host", "datetime"]).reset_index(drop=True)
    base = out[["host", "datetime", "url", "is_client_error"]].copy()

    for w in windows:
        safe = window_suffix(w)
        g = base.groupby("host", sort=False)
        rb = g.rolling(w, on="datetime")
        cnt = rb["url"].count().reset_index(level=0, drop=True)
        err = rb["is_client_error"].mean().reset_index(level=0, drop=True)
        out[f"host_req_count_{safe}"] = cnt.to_numpy()
        out[f"host_client_error_rate_{safe}"] = err.fillna(0).to_numpy()

    return out


def feature_columns_for(windows: list[str]) -> list[str]:
    """Canonical ordered feature names used by models (after engineering)."""
    suffixes = [window_suffix(w) for w in windows]
    if len(set(suffixes)) != len(suffixes):
        raise ValueError(f"Rolling windows must be distinct: {windows}")
    return [
        "hour",
        "dayofweek",
        "month",
        "url_length",
        "response_class",
        "is_file",
        "log_bytes",
        "endpoint_train_count",
        "endpoint_rarity_score",
        "is_rare_endpoint",
        "same_host_minute_seq",
        "is_client_error",
        "is_server_error",
        *(f"host_req_count_{s}" for s in suffixes),
        *(f"host_client_error_rate_{s}" for s in suffixes),
    ]


def build_feature_matrix(df: pd.DataFrame, windows: list[str]) -> tuple[pd.DataFrame, list[str]]:
    cols = feature_columns_for(windows)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X, cols
