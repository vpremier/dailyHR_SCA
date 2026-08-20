#!/usr/bin/env python3
"""Command-line entry point for the conservative MODIS-grid cleanup."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import load_config, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--limit-days", type=int)
    args = parser.parse_args()
    run_pipeline(load_config(args.config), limit_days=args.limit_days)


if __name__ == "__main__":
    main()

