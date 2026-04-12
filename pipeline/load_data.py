"""Load NASA-style TSV access logs from disk."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def load_log_file(filepath: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(
        path,
        sep="\t",
        engine="python",
        encoding="latin1",
        nrows=max_rows,
    )
    return df


def load_all_logs(data_folder: str | Path, max_rows_per_file: int | None = None) -> pd.DataFrame:
    folder = Path(data_folder)
    if not folder.exists():
        raise FileNotFoundError(f"Data folder not found: {folder}")

    frames: list[pd.DataFrame] = []
    for path in sorted(folder.glob("*.tsv")):
        frames.append(load_log_file(path, max_rows=max_rows_per_file))

    if not frames:
        raise ValueError(f"No TSV files found in {folder}")

    combined = pd.concat(frames, ignore_index=True)
    return combined
