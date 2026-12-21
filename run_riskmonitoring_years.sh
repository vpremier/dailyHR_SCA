#!/usr/bin/env bash

# Run all five RiskMonitoring catchments for hy1516 through hy2425.
# Usage: ./run_riskmonitoring_years.sh [START_YEAR [END_YEAR]] [MAIN_OPTIONS ...]
# PYTHON_BIN selects Python; SNOWCOP_LOG_DIR overrides the batch log directory.
# Completed basin/seasons are skipped; set SNOWCOP_SKIP_EXISTING=0 to rerun.

set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
start_year="${1:-2015}"
end_year="${2:-2024}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
main_args=("$@")
catchments=(funes ultental aurina gadertal senales)
batch_log_dir="${SNOWCOP_LOG_DIR:-${project_dir}/logs/RiskMonitoring}"

if [[ ! "${start_year}" =~ ^[0-9]{4}$ || ! "${end_year}" =~ ^[0-9]{4}$ ]]; then
    echo "START_YEAR and END_YEAR must be four-digit years." >&2
    exit 2
fi
if (( 10#${start_year} > 10#${end_year} )); then
    echo "START_YEAR must not be later than END_YEAR." >&2
    exit 2
fi

# Check every config before starting the batch.
for catchment in "${catchments[@]}"; do
    config_path="${project_dir}/config/RiskMonitoring/config_${catchment}.json"
    if [[ ! -r "${config_path}" ]]; then
        echo "Cannot read RiskMonitoring config: ${config_path}" >&2
        exit 2
    fi
done

for catchment in "${catchments[@]}"; do
    echo "Starting ${catchment}: ${start_year}/$((10#${start_year} + 1)) through ${end_year}/$((10#${end_year} + 1))"
    SNOWCOP_CONFIG="${project_dir}/config/RiskMonitoring/config_${catchment}.json" \
    SNOWCOP_LOG_DIR="${batch_log_dir}/${catchment}" \
    SNOWCOP_SKIP_EXISTING="${SNOWCOP_SKIP_EXISTING:-1}" \
        bash "${project_dir}/run_snowcop_years.sh" \
        "${start_year}" "${end_year}" "${main_args[@]}"
done

echo "All RiskMonitoring catchments completed successfully."
