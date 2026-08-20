#!/usr/bin/env python3
"""Run ``main_new.py`` for multiple hydrological years."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


DEFAULT_YEARS = (
    "1314", "1415", 
    "1516", "1617", "1718", "1819", "1920", "2021",
    "2122", "2223", "2324"
)


def normalize_hydrological_year(value):
    """Return a hydrological year in the ``hyXXXX`` configuration format."""
    value = str(value).strip().lower()
    if value.startswith("hy"):
        value = value[2:]
    if not re.fullmatch(r"\d{4}", value):
        raise ValueError(
            f"Invalid hydrological year {value!r}; expected XXXX or hyXXXX"
        )
    if int(value[2:]) != (int(value[:2]) + 1) % 100:
        raise ValueError(
            f"Invalid consecutive hydrological year {value!r}"
        )
    return f"hy{value}"


def parse_arguments():
    project_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run main_new.py sequentially for multiple years."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_directory / "config_snowcop.json",
        help="Base configuration (default: config_snowcop.json).",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        default=DEFAULT_YEARS,
        metavar="XXXX",
        help="Years such as 2021 2122, optionally prefixed with 'hy'.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with later years if one main_new.py run fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the planned runs without launching main_new.py.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    project_directory = Path(__file__).resolve().parent
    main_script = project_directory / "main_new.py"
    config_path = args.config.expanduser().resolve()

    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    if not main_script.is_file():
        raise FileNotFoundError(f"Main script not found: {main_script}")

    with config_path.open(encoding="utf-8") as config_file:
        base_config = json.load(config_file)
    if not isinstance(base_config, dict):
        raise ValueError("The base configuration must contain a JSON object")

    years = [normalize_hydrological_year(year) for year in args.years]
    failures = []

    with tempfile.TemporaryDirectory(prefix="daily_sca_years_") as temp_dir:
        temp_directory = Path(temp_dir)
        for position, hydrological_year in enumerate(years, start=1):
            run_config = dict(base_config)
            run_config["hy_xxxx"] = hydrological_year
            run_config.pop("date_start", None)
            run_config.pop("date_end", None)

            year_config = temp_directory / f"{hydrological_year}.json"
            with year_config.open("w", encoding="utf-8") as config_file:
                json.dump(run_config, config_file, indent=2)
                config_file.write("\n")

            command = [sys.executable, str(main_script), str(year_config)]
            print(
                f"[{position}/{len(years)}] {hydrological_year}: "
                f"{' '.join(command)}",
                flush=True,
            )
            if args.dry_run:
                continue

            try:
                subprocess.run(
                    command,
                    cwd=project_directory,
                    check=True,
                )
            except subprocess.CalledProcessError as error:
                failures.append((hydrological_year, error.returncode))
                if not args.continue_on_error:
                    raise

    if failures:
        summary = ", ".join(
            f"{year} (exit {return_code})"
            for year, return_code in failures
        )
        print(f"Failed runs: {summary}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"Dry run complete: {len(years)} runs planned.")
    else:
        print(f"Completed {len(years)} hydrological-year runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
