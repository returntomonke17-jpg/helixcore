# Staggered HD 4000 submission on the ThinkPad T431s

**Optimized CPU remains the recommended setting for 7B decoding.**
The smaller staggered split cut about 1.9 ms from vocabulary scoring at
both depths. That saved less than 0.4% of the whole token budget. At
3,594 cached tokens the hybrid server spent about 10 ms more per token
overall than its paired CPU control.

## Generation speed

| Run | GPU share | CPU lead | Tokens/s at 2,086 | Tokens/s at 3,594 |
|---|---:|---:|---:|---:|
| [Published 0.13](bandwidth.md), CPU paired with adaptive | 0% | 0% | 1.817 | 1.669 |
| Published 0.13 fixed | 12% | 0% | 1.806 | 1.659 |
| old, 0.13 CPU rerun | 0% | 0% | 1.817 | 1.652 |
| old, 0.13 fixed rerun | 12% | 0% | 1.502 | 1.562 |
| pair, 0.14 CPU | 0% | 0% | 1.794 | 1.650 |
| pair, 0.14 fixed | 12% | 10% | 1.751 | 1.617 |
| small, 0.14 CPU | 0% | 0% | 1.794 | 1.661 |
| small, 0.14 fixed | 8% | 20% | 1.793 | 1.634 |
| now, 0.14 fixed | 8% | 0% | 1.778 | 1.641 |

The previous binary varied substantially. Its short fixed rerun produced
1.713 and 1.290 tokens/s. Both are included. The 0.14 staggered results
beat that rerun but trailed the published 0.13 fixed rates. Compare
each staggered run with the CPU row immediately above it. We reversed
the launch order across depths for each pair.

## Where time went

| Run | Projection ms, short / long | Collection ms, short / long | i915 resident MiB |
|---|---:|---:|---:|
| pair CPU | 49.29 / 49.12 | — | — |
| pair 12% GPU | 46.63 / 46.72 | 1.165 / 1.305 | 60.69 |
| small CPU | 48.86 / 48.90 | — | — |
| small 8% GPU | 46.91 / 47.05 | 0.056 / 0.054 | 35.97 |
| now 8% GPU | 47.08 / 46.96 | 0.058 / 0.054 | 35.97 |

The 12% setting assigned 17,408 rows to the GPU and gave the CPU
about 4.5 ms before GL submission. With 8% the GPU scored 11,264
rows while the CPU got about 9.3 ms up front. Peak server RSS was
4.56 GiB for CPU, 4.68 GiB for the staggered 8% split and 4.71 GiB
for staggered 12%. Sampled i915 residency can overlap RSS.

At the same 8% share, staggering changed throughput by +0.8% at the
shorter depth and −0.4% at the longer one. Immediate submission already
left little collection delay. There is no consistent advantage to
delaying submission, so the default lead stays at zero.

## Method

The test machine ran Linux with an i5-3437U, Intel HD 4000 and 8 GB RAM.
We ran llama.cpp b13815 over SSH with the [same Qwen2.5-7B-Instruct
Q4_K_M weights](ivy.md), four threads, a 4,096-token context, Q8_0 KV
and a 128 MiB plugin cache budget. Each server used the Ivy vocabulary
kernel, direct Q4_K products and grouped Q8_0 attention. The GPU only
handled the first rows of the final Q6_K vocabulary projection during
generation. Percentages refer to that projection, not the whole model.

With immediate submission, GL queues the GPU work before CPU scoring
begins. With a CPU lead, workers first score part of the CPU rows. The
backend queues GL work after those workers finish and uses the same
plan for all remaining rows. This shifts the overlap window without
copying weights or changing which rows each processor owns. Readback
measures driver synchronization and copying after CPU work. We did
not measure hardware memory traffic or GPU execution time directly.

[Raw data](overlap.json) follow launch order. S and L identify 2,086 and
3,594 cached tokens. Each fresh server restored its prefix before one
warmup and two measured 24-token requests. Rates are arithmetic means
of measured server decode rates. Projection and collection times use
all 74 calls per launch, including startup and warmup. The small number
of samples and variability limit what we can infer about performance.

All 42 replies from 14 launches matched within each depth. Each of
the eight hybrid servers reported 74 HD 4000 projections, with no
backend retries. Server swap was zero at each sample. The old reruns
used the previous Python launcher as well as the previous plugin. The
current launcher with zero lead reproduces those settings and adds
zero-valued lead counters.

## Reproduce

Build the [native plugin](../native/README.md) at ac4cbed and at 0.14.
Set OLD and NEW to the respective shared library paths. Install the new
Python package and [prepare the two snapshots](distribution.md#reproducing-the-tests).
Run from the repository root in Bash.

```bash
run_overlap() {
    local plugin="$1" depth="$2" share="$3" lead="$4" snapshot=short.bin
    shift 4
    if [ "$depth" = 280 ]; then snapshot=long.bin; fi
    python native/depth.py .venv/chat/qwen7.gguf --native "$plugin" \
        --restore "$snapshot" --objects "$depth" --percent "$share" \
        --cpu-lead "$lead" --compare-splits "$@"
}
run_overlap "$OLD" 164 12 0 ivy fixed
run_overlap "$OLD" 280 12 0 fixed ivy
run_overlap "$NEW" 164 12 10 fixed ivy
run_overlap "$NEW" 280 12 10 ivy fixed
run_overlap "$NEW" 280 8 20 fixed ivy
run_overlap "$NEW" 164 8 20 ivy fixed
run_overlap "$NEW" 164 8 0 fixed
run_overlap "$NEW" 280 8 0 fixed
```
