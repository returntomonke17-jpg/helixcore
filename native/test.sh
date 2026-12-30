#!/bin/sh
# Require actual GPU work. Then force software GL and verify CPU retry.
set -eu
bin=$(realpath "$1")
out=$(realpath "${2:-build/native}")
export GGML_BACKEND_PATH="$out/libggml-helixcore.so"
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset HELIX_TEST_PAIR HELIX_Q4_ROWS HELIX_CPU_LEAD HELIX_DIRECT_KV HELIX_DIRECT_Q4 HELIX_VECTOR_TEST_ONLY HELIX_ADAPTIVE HELIX_TEST_Q8 HELIX_IVY HELIX_ATTN_PERCENT HELIX_TEST_ATTN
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
grep -q 'matmuls=84 .*retries=0 cache_hits=29 .*vectors=3 .*plan_hits=2 ' "$log"
# Warm at full capacity, probe CPU, then probe half the rows.
export HELIX_CPU_LEAD=25 HELIX_VECTOR_TEST_ONLY=1 HELIX_ADAPTIVE=1 HELIX_IVY=1 HELIX_TEST_ATTN=1 HELIX_ATTN_PERCENT=25
run_check
grep -q 'matmuls=2 gpu_rows=3072 .*retries=0 .*cache_bytes=860160 vectors=2 cpu_vectors=1 .*attn_calls=2 attn_rows=64 kv_bytes=49152 kv_skipped=344064' "$log"
if grep -qw f16c /proc/cpuinfo && grep -qw avx /proc/cpuinfo; then
    grep -q 'lead_calls=2 ' "$log"
fi
export HELIX_CPU_LEAD=75 HELIX_TEST_Q8=1
run_check
grep -q 'matmuls=2 gpu_rows=3072 .*retries=0 .*cache_bytes=1114112 vectors=2 cpu_vectors=1 .*attn_calls=2 attn_rows=64 kv_bytes=49152 kv_skipped=344064' "$log"
if grep -qw f16c /proc/cpuinfo && grep -qw avx /proc/cpuinfo; then
    grep -q 'ivy_calls=3 .*lead_calls=2 ' "$log"
    unset HELIX_TEST_ATTN HELIX_TEST_Q8 HELIX_ADAPTIVE
    export HELIX_DECODE_PERCENT=0
    run_check
    grep -q 'retries=0 .*cache_bytes=0 vectors=0 cpu_vectors=3 .*ivy_calls=3 .*steady_gpu=0 steady_cpu=3 .*lead_calls=0' "$log"
    export HELIX_DECODE_PERCENT=8
    export HELIX_DIRECT_Q4=1 HELIX_DIRECT_KV=1
    run_check
    grep -q 'retries=0 .*plan_hits=2 .*q4_calls=3 kv_calls=3' "$log"
    export HELIX_Q4_ROWS=512
    run_check
    grep -q 'retries=0 .*q4_calls=3 .*hidden_calls=3 hidden_count=1 hidden_bytes=163840 ' "$log"
    HELIX_TEST_PAIR=1 run_check
    grep -q 'retries=0 .*q4_calls=6 .*hidden_calls=3 hidden_count=1 hidden_bytes=327680 .*hidden_pairs=3' "$log"
    HELIX_CACHE_MB=0 run_check
    grep -q 'retries=0 .*q4_calls=3 .*hidden_calls=0 hidden_count=0 ' "$log"
    LIBGL_ALWAYS_SOFTWARE=1 run_check
    grep -q 'retries=1 .*q4_calls=3 .*hidden_calls=0 ' "$log"
fi
unset HELIX_TEST_PAIR HELIX_Q4_ROWS HELIX_CPU_LEAD HELIX_DIRECT_KV HELIX_DIRECT_Q4 HELIX_VECTOR_TEST_ONLY HELIX_ADAPTIVE HELIX_TEST_Q8 HELIX_IVY
export LIBGL_ALWAYS_SOFTWARE=1
run_check
grep -q 'matmuls=0 .*retries=1 ' "$log"
# Exercise a decode failure directly, before any prompt has disabled GL.
export HELIX_VECTOR_TEST_ONLY=1
run_check
grep -q 'matmuls=0 .*retries=1 .*vectors=0' "$log"
