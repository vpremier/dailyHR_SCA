#!/usr/bin/env bash

# Run the SnowCOP workflow for a range of hydrological-season start years.
# For example, 2013 through 2023 runs hy1314, hy1415, ..., hy2324.
# Seasons with all three nonempty primary outputs are skipped by default.
# Set SNOWCOP_SKIP_EXISTING=0 to rerun completed seasons.

set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config_path="${SNOWCOP_CONFIG:-${project_dir}/config/SNOWCOP/config_area03.json}"
python_bin="${PYTHON_BIN:-python3}"

start_year="${1:-2013}"
end_year="${2:-2023}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
main_args=("$@")

if [[ ! "${start_year}" =~ ^[0-9]{4}$ || ! "${end_year}" =~ ^[0-9]{4}$ ]]; then
    echo "Usage: $0 [START_YEAR [END_YEAR]] [MAIN_OPTIONS ...]" >&2
    echo "START_YEAR and END_YEAR must be four-digit years." >&2
    exit 2
fi

if (( 10#${start_year} > 10#${end_year} )); then
    echo "START_YEAR must not be later than END_YEAR." >&2
    exit 2
fi

if [[ ! -r "${config_path}" ]]; then
    echo "Cannot read SnowCOP config: ${config_path}" >&2
    exit 2
fi

run_config="$(mktemp "${TMPDIR:-/tmp}/dailyhr-snowcop-config.XXXXXX.json")"
cleanup() {
    rm -f -- "${run_config}"
}
trap cleanup EXIT

log_dir="${SNOWCOP_LOG_DIR:-${project_dir}/logs}"
mkdir -p -- "${log_dir}"
run_stamp="$(date '+%Y%m%d_%H%M%S')_$$"

for (( year = 10#${start_year}; year <= 10#${end_year}; year++ )); do
    printf -v season 'hy%02d%02d' "$((year % 100))" "$(((year + 1) % 100))"

    skip_message="$("${python_bin}" - "${config_path}" "${run_config}" "${season}" <<'PY'
import json
import os
from pathlib import Path
import sys

source_path, destination_path, season = sys.argv[1:]
with open(source_path, encoding="utf-8") as source:
    config = json.load(source)
config["hy_xxxx"] = season
if os.environ.get("SNOWCOP_SKIP_EXISTING", "1") == "1":
    # The CSV is written last, after both NetCDFs and the comparison plots.
    output_dir = Path(config["outfld"])
    prefix = f"{config['catchment']}_{season}"
    outputs = [output_dir / f"{prefix}_{suffix}" for suffix in (
        "SCF_interp.nc", "SCA_GAM.nc", "SCF_interp.csv",
    )]
    if all(path.is_file() and path.stat().st_size > 0 for path in outputs):
        print(f"Skipping {config['catchment']} {season}: outputs already exist in {output_dir}")
        sys.exit(0)
with open(destination_path, "w", encoding="utf-8") as destination:
    json.dump(config, destination, indent=2)
    destination.write("\n")
PY
    )"

    log_path="${log_dir}/${season}_${run_stamp}.log"
    if [[ -n "${skip_message}" ]]; then
        echo "${skip_message}" | tee -a "${log_path}"
        continue
    fi
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting ${season}; log: ${log_path}" | tee -a "${log_path}"
    if "${python_bin}" -u -X faulthandler "${project_dir}/main.py" \
        --config "${run_config}" "${main_args[@]}" 2>&1 | tee -a "${log_path}"; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Finished ${season}" | tee -a "${log_path}"
    else
        status=$?
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Failed ${season} (exit ${status}); see ${log_path}" | tee -a "${log_path}"
        exit "${status}"
    fi
done

echo "All SnowCOP seasons completed successfully."
