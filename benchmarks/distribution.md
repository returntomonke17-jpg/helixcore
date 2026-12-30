# Vocabulary workload distribution on the T431s

HelixCore 0.12, Linux, HD 4000, Core i5-3437U, four threads. We used
[the same 7B Q4_K_M file](ivy.md), llama.cpp b13815, one 4,096-token
slot and Q8_0 keys and values. The longer test extends the earlier
164-object prompt to 280 objects. It reuses 2,063 tokens and processes
1,532 more to prepare a 3,595-token snapshot. Prefill overlapped setup
and is excluded. All measured servers run sequentially.

Each fresh process restores the corresponding prefix before each of
three requests. The first request warms up the server. The next two
measure 24 forced greedy output tokens after evaluating one input token.
The numbers below exclude startup and snapshot restoration. They measure
one prompt at each depth on one machine.

## Results

[Raw runs in execution order](distribution.json). Rates are arithmetic means
of the measured requests. The Ivy and 24% adaptive rows each have four
requests per depth from two launches. Other current rows have two per
depth from one launch each. RSS is the largest process high-water mark
across the two depths for the new runs. It includes mapped files and may
overlap driver allocations.

| Mode | Tokens/s at 2,086 cached | Tokens/s at 3,594 cached | Peak RSS GiB |
|---|---:|---:|---:|
| Stock CPU | 1.472¹ | 1.248 | 4.56 |
| 0.11 adaptive 8% rerun | 1.838 | 1.682 | 4.69 |
| 0.12 Ivy CPU | 1.816 | 1.676 | 4.56 |
| 0.12 fixed 4% | 1.835 | 1.670 | 4.65 |
| 0.12 fixed 6% | 1.805 | 1.667 | 4.67 |
| 0.12 fixed 12% | 1.821 | 1.667 | 4.73 |
| 0.12 adaptive 8% | 1.853 | 1.661 | 4.69 |
| 0.12 adaptive 24% | 1.798 | 1.678 | 4.86 |

¹ The short stock result comes from the [previous comparison](attention.md),
which measured 1.836 tokens/s with 0.11 adaptive scoring. The deeper stock
result and both 0.11 adaptive controls were run alongside 0.12.

All six adaptive launches used the GPU for every projection after the
initial sweep (366 of 366). At 8% the new scheduler chose 11,264 and
5,120 rows at the two depths. The previous plugin chose 8,192 and zero.
At 24% both deep runs chose 17,408 rows, while the shorter runs chose
17,408 and 35,840. The larger split looked promising in calibration
but averaged 49.47 ms per projection over that process, above the
roughly 48.3 ms Ivy CPU average. The plugin counts include model warmup.
The 0.11 binary lacks the new steady and projection counters. Zeros
for those fields in previous-mode results indicate missing telemetry.

For consistent GPU use with lower memory cost, try the [fixed 4% command](../native/README.md#sustained-hd-4000-scoring).
It used the HD 4000 on 148 of 148 projections. Compared with the matched
Ivy control, decode was 1.0% faster at the shorter depth and 0.4% slower
at the longer depth. The 12% split reduced average projection time to
about 44.8 ms yet gave mixed end-to-end results. These short runs show
sustained offload without a reliable overall throughput gain. The large
advantage over stock includes the CPU kernels.

All tested modes in the new runs returned identical text at each depth.
The servers reported zero retries and no process swap at the sample points.

## Controls

* **Stock** uses llama.cpp without the plugin.
* **Ivy CPU** uses direct Q4_K, grouped Q8_0 attention and the Ivy Bridge
  Q6_K vocabulary kernel with zero GPU rows. The previous packed CPU
  baseline used ggml for the vocabulary, so this new control better
  isolates the GPU contribution.
* **Previous** uses the 0.11 binary from 140bb54 with the earlier adaptive
  8% ceiling, the same Ivy kernel, direct Q4_K and grouped attention.
* **Adaptive** uses 0.12 with a 24% ceiling. A 256 MiB cache budget allows
  35,840 GPU rows. It compares 0, 17,408, 26,624 and 35,840 rows.
  We also retest with the previous 8% ceiling and a 128 MiB cache budget.
  The previous plugin ran with a 256 MiB budget, but its 8% ceiling
  fits either budget. Both 8% profiles reserve 11,264 rows.
* **Fixed** uses 0.12 at 4%, 6% or 12% with the default 128 MiB budget.
  Rounding to groups of 1,024 gives 5,120, 8,192 or 17,408 of 152,064 rows.
  These settings test a sustained GPU share without probes.

The share refers to the output projection alone. The GPU reads cached
packed Q6_K weights while CPU threads score the remaining vocabulary.
Both use the same rounded input. The 0.12 shader processes 32 weights
per fragment. Generation still spends most of its time in the rest of
the model. A projection win can coexist with slower overall decoding.

## Reproducing the tests

Follow the [build guide](../native/README.md). Set PLUGIN to the 0.12
library and OLD to a separately built 0.11 library. Use a private
directory for slot snapshots. They contain prompt state.

```sh
umask 077
bench_depth() {
  python native/depth.py .venv/chat/qwen7.gguf --native "$PLUGIN" \
    --previous "$OLD" "$@"
}
bench_depth --objects 164 --save short.bin --compare-splits cpu
bench_depth --objects 280 --save long.bin --compare-splits cpu
bench_depth --objects 164 --restore short.bin --percent 24 --cache-mib 256 \
  --compare-splits adaptive ivy previous
bench_depth --objects 280 --restore long.bin --percent 24 --cache-mib 256 \
  --compare-splits previous ivy adaptive cpu
bench_depth --objects 280 --restore long.bin --percent 12 --compare-splits fixed ivy
bench_depth --objects 164 --restore short.bin --percent 12 --compare-splits fixed ivy
bench_depth --objects 164 --restore short.bin --percent 24 --cache-mib 256 --compare-splits adaptive
bench_depth --objects 280 --restore long.bin --percent 24 --cache-mib 256 --compare-splits adaptive
bench_depth --objects 280 --restore long.bin --percent 6 --compare-splits fixed
bench_depth --objects 164 --restore short.bin --percent 6 --compare-splits fixed
bench_depth --objects 164 --restore short.bin --percent 4 --compare-splits fixed
bench_depth --objects 280 --restore long.bin --percent 4 --compare-splits fixed
bench_depth --objects 280 --restore long.bin --percent 8 --compare-splits adaptive
bench_depth --objects 164 --restore short.bin --percent 8 --compare-splits adaptive
```

The first two commands recreate snapshots from scratch. For the reported
runs we reused the existing short snapshot and extended it for the longer
prompt. Both methods must restore the expected prefix and leave one
input token to evaluate.
