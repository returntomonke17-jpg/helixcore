#!/bin/sh
# Paired generation-only runs in both orders, without the server or HTTP client.
set -eu
bin=$(realpath "$1")
plugin=$(realpath "$2")
model=$(realpath "$3")
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HELIX_ADAPTIVE=1 HELIX_DECODE_PERCENT=12 HELIX_CACHE_MB=128 HELIX_MIN_BATCH=128
log=$(mktemp)
trap 'rm -f "$log"' EXIT
for mode in cpu adaptive adaptive cpu; do
    unset GGML_BACKEND_PATH
    if [ "$mode" = adaptive ]; then
        export GGML_BACKEND_PATH="$plugin"
    fi
    echo "$mode"
    if ! timeout 180 "$bin/llama-bench" -m "$model" -t 4 -ngl 0 -p 0 -n 32 -r 3 >"$log" 2>&1; then
        cat "$log" >&2
        exit 1
    fi
    grep -E '^helixcore:|tg32|^build:' "$log"
    if [ "$mode" = adaptive ]; then
        grep -q 'retries=0 .* vectors=[1-9][0-9]* cpu_vectors=[1-9]' "$log"
    else
        grep -q 'CPU .*tg32' "$log"
    fi
done
