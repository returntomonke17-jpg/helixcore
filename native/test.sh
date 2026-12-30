#!/bin/sh
# Require actual GPU work. Then force software GL and verify CPU retry.
set -eu
bin=$(realpath "$1")
out=$(realpath "${2:-build/native}")
export GGML_BACKEND_PATH="$out/libggml-helixcore.so"
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset HELIX_VECTOR_TEST_ONLY
export HELIX_DECODE_PERCENT=8 HELIX_MIN_BATCH=16 HELIX_GPU_PERCENT=12 HELIX_CACHE_MB=128
log=$(mktemp)
trap 'rm -f "$log"' EXIT
run_check() {
    if ! timeout 45 "$out/helix-check" "$bin" >"$log" 2>&1; then
        cat "$log"
        exit 1
    fi
    grep '^helixcore:' "$log"
}
run_check
grep -q 'matmuls=84 .*retries=0 cache_hits=29 .*vectors=3' "$log"
export LIBGL_ALWAYS_SOFTWARE=1
run_check
grep -q 'matmuls=0 .*retries=1 ' "$log"
# Exercise a decode failure directly, before any prompt has disabled GL.
export HELIX_VECTOR_TEST_ONLY=1
run_check
grep -q 'matmuls=0 .*retries=1 .*vectors=0' "$log"
