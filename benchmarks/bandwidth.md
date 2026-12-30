# Shared memory and vocabulary scoring on the T431s

Tested on the same Core i5-3437U, HD 4000 and Linux i915 system as
[0.12](distribution.md), with four threads, llama.cpp b13815 and the
[same Qwen2.5-7B-Instruct Q4_K_M weights](ivy.md). The CPU control uses
HelixCore's Ivy vocabulary kernel, direct Q4_K and grouped Q8_0 attention.
The GPU shares only the Q6_K vocabulary projection.

## What changed

A 256-weight Q6_K block previously occupied 256 bytes on the GPU. The
new layout keeps 192 bytes of codes, 16 signed group scales and the
original two-byte block multiplier. It avoids expanding the scales into
16 floats. One fragment now handles a full block and produces one FP32
partial result. The reduction pass reads one partial instead of eight.

| Logical bytes per 256 weights | 0.12 | 0.13 |
|---|---:|---:|
| GPU weight payload | 256 | 210 |
| Partial writes and reads | 64 | 8 |
| Combined | 320 | 218 |

That reduces the weight payload by 18.0% and these combined accesses by
31.9%. These are layout calculations. They exclude activation fetches,
logit output, driver padding, cache effects and synchronization. We did
not measure physical DRAM bandwidth. The CPU still uses its existing
packed weights. On this shared-memory system driver allocations and RSS
can overlap, so their sum would overstate memory use.

The adaptive scheduler records the time from CPU completion to GPU
readback completion. This includes copying output and waiting on the
driver. It now checks for repeated delays and prefers a close alternative
with less waiting. See the [thresholds and controls](../native/README.md).

## Token generation

| Mode | Tokens/s at 2,086 cached | Tokens/s at 3,594 cached | i915 resident MiB |
|---|---:|---:|---:|
| 0.12 Ivy CPU rerun | 1.822 | 1.660 | — |
| 0.12 fixed 4% rerun | 1.795 | 1.684 | 25.38 |
| 0.12 fixed 12% rerun | 1.820 | 1.658 | 74.94 |
| 0.13 fixed 4% | 1.821 | 1.639 | 19.51 |
| 0.13 fixed 12% | 1.806 | 1.659 | 60.69 |
| 0.13 fixed 16% | 1.796 | 1.654 | 69.08 |
| 0.13 Ivy CPU, paired with adaptive | 1.817 | 1.669 | — |
| 0.13 adaptive, 16% ceiling | 1.804 | 1.670 | 69.08 |

The last two rows use four measured requests per depth in opposite launch
orders. Adaptive trailed by 0.7% at the shorter prefix and led by 0.09%
at the deeper one, where the difference changed sign with run order.
Three of four adaptive launches selected 16,384 GPU rows. The first
short launch chose CPU. Peak server RSS was 4.74 GiB adaptive and
4.56 GiB CPU. Use the optimized CPU for predictable latency and the
lowest memory use. The results do not establish a consistent speedup.

At a fixed 12% (17,408 rows), sampled i915 resident memory fell by 19%.
The new projection averaged 44.5–44.7 ms per call at the two depths,
compared with 48.5–48.6 ms on the corresponding CPU controls. The
difference did not carry through to whole-token throughput. At 16%
(22,528 rows) the mean collection cost reached 3.47–4.14 ms. In the
adaptive sweeps the 16,384-row candidate had a median readback of
56 microseconds on every launch.

The [published 0.12 results](distribution.md) for fixed 4% were 1.835
and 1.670 tokens/s. Even the same binary varied across sessions. Small
differences on a single prompt should be treated with caution.

## Method

[Raw results](bandwidth.json) are in execution order. Servers ran one at
a time over SSH. A fresh server restored the same 4,096-cell Q8_0 slot
snapshot before each request. Every request reused either 2,086 or
3,594 tokens, evaluated one input token and forced 24 greedy outputs.
Each launch had one warmup and two measured requests. Rates average
the measured requests. Projection and collection times use lifetime
totals divided by the number of projections, including warmup. Startup,
snapshot restoration and initial packing are outside request timing.

All 72 replies across 24 server launches matched within each depth.
No server reported retries or swap at the sampling points. i915 figures
are the mean of the resident client readings after measured requests.

The old and same runs use the 0.12 binary at 6edc25f. The new and pair
runs test the compact shader before the adaptive timing change, with
adaptation off. The final and reverse runs test the release scheduler. The fixed 12%
row for 0.13 averages four timed requests per depth, while the other
fixed rows and 0.12 CPU row have two each. The extra CPU controls
paired with 0.13 fixed 12% measured 1.812 and 1.675 tokens/s. S and L
indicate the shorter and longer prefixes respectively.

## Reproduce

Follow the [native build instructions](../native/README.md) for 0.12 at
6edc25f and the new plugin. Set OLD and NEW to their library paths.
See [snapshot preparation](distribution.md#reproducing-the-tests) for
the exact short and long prefixes. With the Python package installed,
run these commands in a Bash shell from the repository root.

```bash
run_depth() {
    local plugin="$1" depth="$2" percent="$3" snapshot=short.bin
    shift 3
    if [[ "$depth" == 280 ]]; then snapshot=long.bin; fi
    python native/depth.py .venv/chat/qwen7.gguf --native "$plugin" \
        --restore "$snapshot" --objects "$depth" --percent "$percent" \
        --cache-mib 128 --compare-splits "$@"
}
run_depth "$OLD" 164 4 ivy fixed
run_depth "$OLD" 280 4 fixed ivy
for pct in 4 12 16; do run_depth "$NEW" 164 "$pct" fixed; done
for pct in 16 12 4; do run_depth "$NEW" 280 "$pct" fixed; done
run_depth "$NEW" 280 12 ivy fixed
run_depth "$NEW" 164 12 fixed ivy
run_depth "$OLD" 164 12 fixed
run_depth "$OLD" 280 12 fixed
run_depth "$NEW" 164 16 ivy adaptive
run_depth "$NEW" 280 16 adaptive ivy
run_depth "$NEW" 280 16 ivy adaptive
run_depth "$NEW" 164 16 adaptive ivy
```
