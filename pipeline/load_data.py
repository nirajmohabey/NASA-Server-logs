"""Read bounded tails of NASA TSV files, one request per physical line."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd

FILE_ROWS = 100_000
TOTAL_ROWS = 200_000
FILE_BYTES = 32 * 1024**2
TOTAL_BYTES = 64 * 1024**2


def _read_tail(path: Path, rows: int, budget: int) -> tuple[pd.DataFrame, int]:
    if rows <= 0 or budget <= 0:
        raise ValueError("Log budgets must be positive")
    with path.open("rb") as source:
        header = source.readline(min(4096, budget))
        if header.startswith(b"version https://git-lfs"):
            raise ValueError(
                f"{path} is a Git LFS pointer, not the log itself. "
                "Install Git LFS, then run: git lfs install && git lfs pull"
            )
        if not header.endswith(b"\n"):
            raise ValueError("Incomplete TSV header")
        used = len(header)
        cursor = source.seek(0, 2)
        chunks = []
        lines = 0
        # Start with the freshest complete requests, even for very large files.
        while cursor > len(header) and lines <= rows and used < budget:
            count = min(65536, cursor - len(header), budget - used)
            cursor -= count
            source.seek(cursor)
            block = source.read(count)
            if len(block) != count:
                raise ValueError("Log changed while reading")
            chunks.append(block)
            lines += block.count(b"\n")
            used += count
    tail = b"".join(reversed(chunks))
    if cursor > len(header):
        tail = tail.partition(b"\n")[2]  # discard a partial first record
    lines = tail.removesuffix(b"\n").rsplit(b"\n", rows)
    payload = header + b"\n".join(lines[-rows:])
    with pd.read_csv(BytesIO(payload), sep="\t", engine="python", encoding="latin1",
                     dtype={"host": str}, chunksize=min(rows, 4096), nrows=rows) as chunks:
        return pd.concat(chunks, ignore_index=True), used


def load_log_file(filepath: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    return _read_tail(Path(filepath), FILE_ROWS if max_rows is None else max_rows, FILE_BYTES)[0]


def load_all_logs(
    data_folder: str | Path,
    max_rows_per_file: int = FILE_ROWS,
    max_total_rows: int = TOTAL_ROWS,
    max_bytes_per_file: int = FILE_BYTES,
    max_total_bytes: int = TOTAL_BYTES,
) -> pd.DataFrame:
    folder = Path(data_folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Data folder not found: {folder}")
    frames = []
    remaining_rows = int(max_total_rows)
    remaining_bytes = int(max_total_bytes)
    for path in sorted(folder.glob("*.tsv"), key=lambda p: p.name, reverse=True):
        if remaining_rows <= 0 or (remaining_bytes < 4096 and frames):
            break
        frame, used = _read_tail(path, min(remaining_rows, int(max_rows_per_file)),
                                min(remaining_bytes, int(max_bytes_per_file)))
        remaining_rows -= len(frame)
        remaining_bytes -= used
        frames.append(frame)
    if not frames:
        raise ValueError(f"No TSV files or empty input budget for {folder}")
    return pd.concat(frames, ignore_index=True)
