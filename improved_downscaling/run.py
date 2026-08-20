#!/usr/bin/env python3
"""Command-line entry point for improved snow downscaling."""

from __future__ import annotations

import argparse
from pathlib import Path

from improved_downscaling.pipeline import load_config, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON configuration file")
    parser.add_argument(
        "--limit-days",
        type=int,
        help="Only process the first N days (useful for a smoke test)",
    )
    args = parser.parse_args()
    run_pipeline(load_config(args.config), limit_days=args.limit_days)


if __name__ == "__main__":
    main()
