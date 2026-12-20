#!/usr/bin/env bash
# Usage: bash profils/qwen4-mini.sh flux8 --ids 1,2,3 --ctx 2048 --n 32
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
if (( $# < 2 )); then
  echo "usage: $0 PROFILE --ids LIST [--ctx N] [--n N] [--tune k=v]" >&2
  exit 2
fi
profile=$1
shift
[[ $profile =~ ^[[:alnum:]-]+$ && -f "$base/qwen4-$profile.tune" ]] || {
    echo "Profil Qwen4 inconnu, consulter $base/qwen4-*.tune" >&2
    exit 2
}
model=${MODEL:-/opt/models/Qwen4-35B-A3B}
table=${NGRAM:-${NDIR:-$HOME/zx-qwen4-780m/ngram}/ngram_int8.bin}
binary=${BINARY:-${CARGO_TARGET_DIR:-$base/../target}/release/herbert-vk-ids}
export HERBERT_CACHE=${HERBERT_CACHE:-0}
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/radeon_icd.json}
flags=()
while IFS= read -r option || [[ -n "$option" ]]; do
    [[ -z "$option" ]] || flags+=(--tune "$option")
done <"$base/qwen4-$profile.tune"
exec "$binary" "$model" "${flags[@]}" --tune "ple.ngram=$table" "$@"
