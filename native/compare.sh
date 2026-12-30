#!/bin/sh
# Compare old and new plugins in reverse order on the same local GGUF.
# Usage: native/compare.sh BIN OLD_PLUGIN NEW_PLUGIN MODEL decode|attention
set -eu
bin=$(realpath "$1")
old=$(realpath "$2")
new=$(realpath "$3")
model=$(realpath "$4")
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HELIX_CACHE_MB=128 HELIX_MIN_BATCH=2048 HELIX_GPU_PERCENT=12
case "$5" in
    decode)
        modes="cpu old ivy ivy old cpu"
        export HELIX_ADAPTIVE=1 HELIX_DECODE_PERCENT=12 HELIX_ATTN_PERCENT=0
        set -- -p 0 -n 24 ;;
    attention)
        modes="cpu attention attention cpu"
        export HELIX_ADAPTIVE=0 HELIX_DECODE_PERCENT=0 HELIX_ATTN_PERCENT=25
        set -- -p 128 -n 0 -fa on ;;
    *) exit 2 ;;
esac
log=$(mktemp)
trap 'rm -f "$log"' EXIT
for mode in $modes; do
    unset GGML_BACKEND_PATH
    export HELIX_IVY=0
    case "$mode" in
        old) export GGML_BACKEND_PATH="$old" ;;
        ivy) export GGML_BACKEND_PATH="$new" HELIX_IVY=1 ;;
        attention) export GGML_BACKEND_PATH="$new" ;;
    esac
    echo "$mode"
    if ! timeout 240 "$bin/llama-bench" -m "$model" -t 4 -ngl 0 -r 2 "$@" >"$log" 2>&1; then
        cat "$log" >&2
        exit 1
    fi
    grep -E '^helixcore:|tg24|pp128|^build:' "$log"
    case "$mode" in
        cpu) grep -Eq 'CPU .* (tg24|pp128)' "$log" ;;
        old) grep -Eq 'retries=0 .* vectors=[1-9]' "$log" ;;
        ivy) grep -Eq 'retries=0 .* vectors=[1-9].* ivy_calls=[1-9]' "$log" ;;
        attention) grep -Eq 'matmuls=0 .*retries=0 .* attn_calls=[1-9]' "$log" ;;
    esac
done
