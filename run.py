#!/usr/bin/env python3
"""Single entrypoint for the log anomaly detection decision system."""

from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.orchestrator import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run log anomaly detection pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration (default: configs/default.yaml)",
    )
    parser.add_argument("--evaluate", action="store_true", help="Run synthetic evaluation in a separate directory.")
    args = parser.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise SystemExit(f"Config not found: {cfg_path.resolve()}")
    run_pipeline(cfg_path, evaluate=args.evaluate)


if __name__ == "__main__":
    main()
