# T431s measurements for HelixCore 0.10

The test machine has a Core i5-3437U, Intel HD 4000, 7.6 GiB usable RAM
and Linux i915. We used four CPU threads and the same
[Qwen2.5-7B-Instruct Q4_K_M file and llama.cpp b13815](ivy.md) as before.
The [native guide](../native/README.md#quantized-kv-storage-and-packed-q4_k)
covers setup, payload calculations and restrictions.

## A real 2,082-token input

The [long prompt run](context.json) used the new launcher with the
0.9 plugin (295391d), adaptive 8% vocabulary split, Ivy kernels,
4,096 cells, Q8_0 keys and values, and no saved-prompt RAM cache.
It tested live-slot reuse. Setup and kernel tests overlapped prefill,
so these times are unsuitable for a CPU speed comparison.

| Question | Reused tokens | New input tokens | Reply | Wall time |
|---|---:|---:|---|---:|
| Project codename at the beginning | 0 | 2,082 | Amber Finch | 690.59 s |
| Shape of object 120 | 2,064 | 18 | Cube | 12.56 s |

The first request spent 688.43 s in prefill. Peak server RSS was
4.72 GiB and the process reported 6.99 MiB of swap after the first
request. The second request handled only the changed suffix. The
repetitive prompt checks retrieval and prefix caching only. These
two answers cannot establish general model quality.

```sh
python native/context_probe.py .venv/chat/qwen7.gguf --native "$OLD_PLUGIN"
```

## 8,192-token capacity

For comparison with [0.9](large.json), every fresh server gets one
warmup and one timed request. Both use the same 48-token mesh question
with prompt reuse disabled and 24 forced greedy output tokens. These
requests test allocation and short-request throughput at larger capacity.
They do not measure decoding with 8,192 occupied cells. Peak RSS includes
mapped file pages and may overlap with i915 allocations.

Run from the repo root with the Python package installed. Set PLUGIN
to the new shared library. Each command gets its own server process.

```sh
measure7() {
  python native/measure.py .venv/chat/qwen7.gguf --context 8192 \
    --prompt-cache-mib 0 --tokens 24 --repeats 1 --kv-budget-mib "$@"
}
measure7 238
measure7 238 --native "$PLUGIN" --ivy --percent 8 --adaptive --direct-q4
measure7 238 --native "$PLUGIN" --ivy --percent 8 --adaptive
measure7 182
measure7 448
measure7 238 --native "$PLUGIN" --direct-q4
```

[Raw results in run order](kv.json). Each row shows the median rate,
median wall time, and maximum peak RSS across the listed server runs.
All 20 replies including warmups matched. No server reported process swap.

| Mode | KV | Runs | Decode tokens/s | Wall s | Peak RSS GiB |
|---|---|---:|---:|---:|---:|
| Stock CPU | F16 | 1 | 1.822 | 27.21 | 4.88 |
| Stock CPU | Q8_0 | 3 | 1.833 | 27.19 | 4.68 |
| Stock CPU | mixed | 1 | 1.810 | 27.32 | 4.63 |
| Ivy + adaptive GPU | Q8_0 | 1 | 1.787 | 27.56 | 4.81 |
| Direct Q4_K CPU | Q8_0 | 1 | 1.993 | 26.12 | 4.68 |
| Direct Q4_K + Ivy + adaptive GPU | Q8_0 | 3 | 1.992 | 26.24 | 4.81 |

The three direct hybrid trials ranged from 1.986 to 1.993 tokens/s,
above all three Q8_0 stock CPU trials (1.822–1.838). The medians show
8.7% faster decoding and 3.5% lower request latency. The earlier 0.9
hybrid measured 1.834 tokens/s and 27.27 s at 2,048 cells with F16.
The matched 8,192-cell control is the stronger comparison.

The new kernel ran 7,736 times per direct server with zero retries.
The adaptive scheduler selected 5,120, 11,264 and zero GPU rows.
The CPU-only direct run matched the hybrid speed while using less RAM.
This implicates the CPU kernel as the main gain. The GPU's independent
benefit is unresolved. The mixed preset reduced anonymous memory, but
differences in resident file pages also affect RSS. KV compression
mainly buys capacity here.

## Decode with 2,086 tokens already cached

```sh
python native/depth.py .venv/chat/qwen7.gguf --native "$PLUGIN"
```

The stock CPU server filled 2,087 tokens once in 628.19 s. Each request
restored the same temporary slot snapshot at 4,096 capacity with Q8_0
keys and values. llama.cpp reused 2,086 tokens and evaluated one input
token. The [raw results](depth.json) include one warmup and two measured
24-token greedy completions per mode, run in table order. Times below
exclude snapshot restore and initial prefill. RSS is the process high-water
mark, which includes initial prefill for the stock server only.

| Mode | Mean decode tokens/s | Mean request s | Peak RSS GiB |
|---|---:|---:|---:|
| Stock CPU | 1.471 | 16.32 | 4.66 |
| Direct Q4_K + Ivy + adaptive GPU | 1.608 | 14.93 | 4.69 |
| Direct Q4_K CPU | 1.598 | 15.03 | 4.56 |

The adaptive setup decoded 9.3% faster than stock CPU. It ran ten GPU
projections across warmup and measured requests and selected zero GPU
rows after probing. The gain cannot be attributed to GPU scoring. Both
direct modes completed 12,100 packed operations without retries. All
three processes showed zero swap at the sample points.

**Output caveat.** Each mode repeated its own answer. Both direct modes
continued “a cube involves defining the vertices” where stock ggml
continued “a cube can be done using various”. The kernel passes synthetic
score checks against ggml (absolute error below 0.0001), but differences
in numerical evaluation can change greedy generation. This comparison
holds token count and starting state fixed. Generated token IDs can vary.
Use stock ggml for reference outputs. These short trials cover one model
and one laptop.
