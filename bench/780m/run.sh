#!/usr/bin/env bash
# Usage from the project root: MODEL=... NGRAM=... bash bench/780m/run.sh short|long NEW_DIRECTORY
set -euo pipefail
: "${MODEL:?Set MODEL to the local Qwen4 checkpoint directory}"
: "${NGRAM:?Set NGRAM to the converted ngram_int8.bin file}"
test -r "$MODEL/tokenizer-compat/tokenizer.json"
test -r "$NGRAM"
case "${1:-}" in
    short) bin=q4-native ;;
    long) bin=q4-long ;;
    *) echo "usage: $0 short|long NEW_DIRECTORY" >&2; exit 2 ;;
esac
export MODEL=$(realpath "$MODEL")
export NGRAM=$(realpath "$NGRAM")
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/radeon_icd.json}
export HERBERT_CACHE=0
exe=$(realpath "${CARGO_TARGET_DIR:-target}/release/$bin")
test -x "$exe"
mkdir "$2"
out=$(realpath "$2")
cd "$(dirname "$0")"
if [[ $1 == short ]];then
    export CAP=2048 REPEAT=2 LIMIT=384 RESIDENT=1 CORPUS="$out/warmup.json"
    python3 -B -c 'import json;print(json.dumps(dict(fr0=[198]*96)))' >"$CORPUS"
else
    export CAP=204800 PLAN=tools/plan.tsv
    JOB=check "$exe"
fi
for JOB in plain mtp; do
    export JOB SAVE="$out/$JOB"
    export THERMAL="$SAVE/cool.jsonl"
    mkdir "$SAVE"
    if [[ $JOB == plain ]]; then
        profile=grille4
        export BITS=16,8p
        extra=(mtp.draft=0)
    else
        profile=mtpgrille
        export BITS=8p,16
        extra=()
    fi
    if [[ $1 == long ]];then profile=$profile-kv8p;fi
    mapfile -t args <"../../profils/qwen4-$profile.tune"
    "$exe" "${args[@]}" "ple.ngram=$NGRAM" "${extra[@]}" >"$SAVE/raw.jsonl" 2>"$SAVE/run.log" || { tail -c 800 "$SAVE/run.log";exit 1; }
done
if [[ $1 == short ]];then python3 -B tools/report.py "$out"/{plain,mtp}/raw.jsonl;fi
