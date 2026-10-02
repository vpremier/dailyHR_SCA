#!/usr/bin/env bash

# Run the SnowCOP workflow for a range of hydrological-season start years.
# For example, 2013 through 2023 runs hy1314, hy1415, ..., hy2324.

set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config_path="${SNOWCOP_CONFIG:-${project_dir}/config/config_snowcop.json}"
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

for (( year = 10#${start_year}; year <= 10#${end_year}; year++ )); do
    printf -v season 'hy%02d%02d' "$((year % 100))" "$(((year + 1) % 100))"

    "${python_bin}" - "${config_path}" "${run_config}" "${season}" <<'PY'
import json
import sys

source_path, destination_path, season = sys.argv[1:]
with open(source_path, encoding="utf-8") as source:
    config = json.load(source)
config["hy_xxxx"] = season
with open(destination_path, "w", encoding="utf-8") as destination:
    json.dump(config, destination, indent=2)
    destination.write("\n")
PY

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting ${season}"
    "${python_bin}" "${project_dir}/main.py" \
        --config "${run_config}" "${main_args[@]}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Finished ${season}"
done

echo "All SnowCOP seasons completed successfully."
