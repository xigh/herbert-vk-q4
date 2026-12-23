#!/usr/bin/env bash
# Read-only inventory of the current Linux host. Run locally on the test machine.
set -euo pipefail

if [[ $# != 1 || $(uname -s) != Linux ]]; then
    echo "Usage on Linux: bash collect.sh NEW_OUTPUT_DIR" >&2
    exit 2
fi
out=$1
mkdir "$out"
export LC_ALL=C

run() {
    local name=$1
    shift
    if "$@" >"$out/$name.txt" 2>&1; then
        printf '%s\t0\n' "$name"
    else
        local status=$?
        printf '%s\t%s\n' "$name" "$status"
    fi
}

sysfs() {
    local f
    for f in "$@"; do
        [[ -r "$f" && -f "$f" ]] || continue
        printf '\n[%s]\n' "$f"
        cat "$f" || true
    done
}

{
    run utc date -u +%FT%TZ
    run kernel uname -srmo
    run distribution cat /etc/os-release
    run dmi sysfs /sys/class/dmi/id/{sys_vendor,product_name,bios_version,bios_date}
    run cpu lscpu
    run ram cat /proc/meminfo
    run numa numactl --hardware
    run pci lspci -nnk
    run storage lsblk -o NAME,TYPE,SIZE,ROTA,TRAN,MODEL
    run vulkan vulkaninfo
    run hsa rocminfo
    run rocm_smi amd-smi static
    run perf_events perf list --details
    run pmu ls /sys/bus/event_source/devices
    run power sysfs /sys/firmware/acpi/platform_profile /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
    run kfd sysfs /sys/class/kfd/kfd/topology/nodes/*/{gpu_id,properties} \
        /sys/class/kfd/kfd/topology/nodes/*/{caches,mem_banks,io_links}/*/properties
    run drm_permissions ls -l /dev/kfd /dev/dri/renderD*
    run amdgpu sysfs /sys/class/drm/card[0-9]*/device/{vendor,device,revision,mem_info_vram_total,mem_info_vis_vram_total,mem_info_gtt_total,power_dpm_force_performance_level,pp_dpm_sclk,pp_dpm_mclk}
    run compiler clang --version
    run rust rustc -Vv
    run glslc glslc --version
    run profiler rocprofv3 --version
    run git_head git rev-parse HEAD
    run git_status git status --short --untracked-files=normal
} >"$out/status.tsv"
