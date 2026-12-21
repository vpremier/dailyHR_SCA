#!/usr/bin/env bash

# Usage: ./run_dischma_years.sh [START_YEAR [END_YEAR]] [MAIN_OPTIONS ...]
# Defaults to the ten hydrological seasons from 2015/16 through 2024/25.
# PYTHON_BIN selects Python and SNOWCOP_LOG_DIR overrides the log directory.
# Set SNOWCOP_SKIP_EXISTING=0 to process seasons with existing outputs.

set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
start_year="${1:-2015}"
end_year="${2:-2024}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi

export SNOWCOP_CONFIG="${project_dir}/config/config_dischma.json"
export SNOWCOP_LOG_DIR="${SNOWCOP_LOG_DIR:-${project_dir}/logs/Dischma}"
export SNOWCOP_SKIP_EXISTING="${SNOWCOP_SKIP_EXISTING:-1}"

exec bash "${project_dir}/run_snowcop_years.sh" "${start_year}" "${end_year}" "$@"
