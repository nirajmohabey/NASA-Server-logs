"""Basic cleaning and temporal parsing for access logs."""

from __future__ import annotations

import pandas as pd


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in ("referer", "useragent"):
        if col in out.columns:
            out[col] = out[col].fillna("unknown")
    if "logname" in out.columns:
        out["logname"] = out["logname"].fillna("-")

    out["time"] = pd.to_numeric(out["time"], errors="coerce")
    out = out.dropna(subset=["time", "host", "url", "response"])

    out["datetime"] = pd.to_datetime(out["time"], unit="s", utc=False)
    out["hour"] = out["datetime"].dt.hour
    out["dayofweek"] = out["datetime"].dt.dayofweek
    out["month"] = out["datetime"].dt.month
    out["minute_bucket"] = out["datetime"].dt.floor("min")

    return out.reset_index(drop=True)
