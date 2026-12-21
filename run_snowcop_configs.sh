#!/usr/bin/env bash

# Run every SNOWCOP area config for each hydrological season in the range.
# Defaults to hy1314 through hy2324. main.py writes to each config's outfld;
# this runner creates no temporary files and does not redirect output.

set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python3}"
start_year="${1:-2013}"
end_year="${2:-2023}"

if [[ ! "${start_year}" =~ ^[0-9]{4}$ || ! "${end_year}" =~ ^[0-9]{4}$ ]]; then
    echo "Usage: $0 [START_YEAR [END_YEAR]]" >&2
    echo "Years must be four digits, for example: $0 2015 2020" >&2
    exit 2
fi
if (( 10#${start_year} > 10#${end_year} )); then
    echo "START_YEAR must not be later than END_YEAR." >&2
    exit 2
fi

for config in "${project_dir}"/config/SNOWCOP/config_area*.json; do
    for (( year = 10#${start_year}; year <= 10#${end_year}; year++ )); do
        printf -v season 'hy%02d%02d' "$((year % 100))" "$(((year + 1) % 100))"
        mapfile -t required_outputs < <("${python_bin}" - "${config}" "${season}" <<'PY'
import json
from pathlib import Path
import sys

config_path, season = sys.argv[1:]
with open(config_path, encoding="utf-8") as source:
    config = json.load(source)
prefix = f"{config['catchment']}_{season}"
outfld = Path(config["outfld"])
for suffix in (
    "SCF_interp.nc",
    "SCA_GAM.nc",
    "SCF_interp.csv",
    "animation.html",
):
    print(outfld / f"{prefix}_{suffix}")
PY
        )
        reconstruction_complete=true
        for output in "${required_outputs[@]:0:3}"; do
            if [[ ! -s "${output}" ]]; then
                reconstruction_complete=false
                break
            fi
        done
        if [[ "${reconstruction_complete}" == true ]]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Reusing existing reconstruction for ${config} ${season}"
        else
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running ${config} for ${season}"
            "${python_bin}" -u -X faulthandler "${project_dir}/main.py" \
                --config "${config}" --season "${season}"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Finished ${config} for ${season}"
        fi

        html_output="${required_outputs[3]}"
        if [[ -s "${html_output}" ]]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Skipping existing HTML ${html_output}"
        else
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Rendering HTML ${html_output}"
            "${python_bin}" -u -X faulthandler "${project_dir}/animate_daily_sca.py" \
                --config "${config}" --season "${season}" --output "${html_output}"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] HTML animation saved: ${html_output}"
        fi
    done
done

echo "All SNOWCOP configs and seasons completed successfully."
