#!/usr/bin/env bash
# Print available AMD GPU sysfs telemetry. No background service or clock changes.
set -euo pipefail

if [[ $# != 3 || ! $2 =~ ^[0-9]+([.][0-9]+)?$ || ! $3 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash sample.sh /sys/class/drm/cardN SECONDS COUNT" >&2
    exit 2
fi
device="$1/device"
[[ $(cat "$device/vendor") == 0x1002 ]]
shopt -s nullglob
printf 'utc\tattribute\tvalue\n'
for ((i=0; i<$3; ++i)); do
    utc=$(date -u +%FT%T.%NZ)
    for f in "$device"/{gpu_busy_percent,mem_info_vram_used,mem_info_gtt_used,pp_dpm_sclk,pp_dpm_mclk} \
        "$device"/hwmon/hwmon*/{temp*_input,power*_average,power*_input,freq*_input}; do
        [[ -r "$f" ]] || continue
        value=$(tr '\n' ' ' <"$f") || continue
        printf '%s\t%s\t%s\n' "$utc" "${f#"$device/"}" "$value"
    done
    if ((i+1 < $3)); then sleep "$2"; fi
done
