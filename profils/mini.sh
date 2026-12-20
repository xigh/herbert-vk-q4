#!/usr/bin/env bash
# Usage: bash profils/mini.sh mini-s8-q8 target/release/herbert-vk-chat MODEL --ctx 200192 ...
set -euo pipefail
if (( $# < 3 )); then
  echo "usage: mini.sh PROFILE HERBERT_BINARY MODEL [OPTIONS...]" >&2
  exit 2
fi
profile=$1
binary=$2
model=$3
shift 3
case "$profile" in
  mini-s8-q2|mini-s8-q4|mini-s8-q8) ;;
  *) echo "unknown mini profile $profile" >&2; exit 2;;
esac
base=$(cd "$(dirname "$0")" && pwd)
flags=()
while IFS= read -r kv; do
  [[ -n "$kv" ]] || continue
  flags+=(--tune "$kv")
done < "$base/$profile.tune"
exec "$binary" "$model" "${flags[@]}" "$@"
