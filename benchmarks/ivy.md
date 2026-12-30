# Ivy Bridge kernels and GPU attention on the ThinkPad T431s

HelixCore 0.9, llama.cpp b13815 (68ce80193), Linux i915, Intel HD 4000,
Core i5-3437U, four CPU threads and 7.6 GiB usable RAM. All measurements
ran directly on the laptop. The old plugin is [0.8](execution.md) built
from cb5a6fd. Both new paths are opt-in.

## Does a 7B model fit?

Yes for this model and context. We used
[Qwen2.5-7B-Instruct Q4_K_M](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/blob/8911e8a47f92bac19d6f5c64a2e2095bd2f7d031/Qwen2.5-7B-Instruct-Q4_K_M.gguf),
4,683,074,240 bytes, renamed to qwen7.gguf on the laptop. The SHA-256
matched `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`.
The Q6_K output projection has 152,064 rows of width 3,584.

The server used one slot and a 2,048-token context. Each mode completed
one warmup and one timed request with the same 48-token prompt, cache
disabled and 24 forced output tokens. The hybrid mode enabled Ivy Bridge
CPU kernels with adaptive GPU vocabulary scoring capped at 8%. Prompt
attention stayed on the CPU. [Raw server measurements](large.json) include
the truncated replies, memory readings and counters.

| Mode | Decode tokens/s | Prompt s | Wall s | Peak RSS GiB | Server swap MiB |
|---|---:|---:|---:|---:|---:|
| CPU only | 1.823 | 14.624 | 27.243 | 4.27 | 0 |
| Ivy Bridge + HD 4000 | 1.834 | 14.719 | 27.265 | 4.51 | 0 |

All four fixed-length replies matched. The plugin selected 8,192 GPU
rows, executed 50 Ivy Bridge kernels, 47 GPU projections and three CPU
probes with no retries. The small difference in throughput from a single
timed request per mode cannot establish a speedup. The timed hybrid run
took about 22 ms longer overall.

A separate greedy request at a fixed 8% share asked how many vertices,
edges and faces a cube has. The model answered “A cube has 8 vertices,
12 edges, and 6 faces.” and stopped naturally. That server peaked at
4.68 GiB RSS. The operating system reported 25 MiB of system-wide swap
in use around the runs. None of the three servers showed process swap.
RSS includes mapped file pages and can overlap with driver allocations.
The tests used short prompts. They do not establish peak requirements
for a filled context, more slots or a different quantization.

## Direct llama-bench comparisons

We compared both Qwen2.5 Instruct Q4_K_M models after the 7B download and
checksum finished. Each run reports two repetitions. Decode uses 24 tokens,
four threads, and a 12% ceiling with adaptive scheduling for both plugins.
Run order is CPU, 0.8, 0.9, then the reverse. Averages use the displayed
run means. These are shorter than the [0.8 historical runs](execution.md)
of 32 tokens each. Use the adjacent CPU and 0.8 reruns for comparison.

| Model | CPU tokens/s | 0.8 tokens/s | 0.9 tokens/s | vs 0.8 | vs CPU |
|---|---:|---:|---:|---:|---:|
| Qwen 0.5B | 17.055 | 16.460 | 16.985 | +3.2% | −0.4% |
| Qwen 1.5B | 7.995 | 7.845 | 7.950 | +1.3% | −0.6% |

The [run log](ivy-bench.txt) includes the individual means, variability
and offload counters. Both plugin averages improved over the 0.8 reruns.
Neither model reliably beat CPU-only. The older [32-token tests](execution.md)
reported 16.77 and 7.92 tokens/s for the 0.8 plugin. The 0.9 CPU probes
inside the plugin use the Ivy kernel, while the standalone CPU baseline
uses stock ggml throughout.

## Isolated prompt attention

We used the same 128-token llama-bench prompt workload and flash attention
on both paths. We disabled decode offload and set the prompt matrix
threshold to 2,048. This isolates the effect of splitting attention within
a full model prompt. It does not time just the attention shader.

For the 0.5B model, CPU-only achieved 33.28 and 31.82 prompt tokens/s
and the hybrid runs achieved 32.90 and 32.75. Their means were 32.55
and 32.83, a 0.8% difference within the run variation. Both hybrid
processes completed 72 attention operations, including warmup, with zero
retries and no other offload. For the GPU's first 32 of 128 query rows,
causal masking allowed 32 of 256 key positions to be uploaded. Each
process submitted 1.125 MiB of KV data and skipped 7.875 MiB, saving
87.5% of that upload payload. This measures avoided uploads relative to
sending all keys and values. It does not measure total DRAM bandwidth.

The standalone attention check compares a grouped-query, causal graph
against ggml CPU output at widths 64 and 128. The native GPU tests also
exercise fallback by forcing software rendering.

## Combined long-prompt chat

The [end-to-end comparison](ivy-chat.json) used Qwen2.5 0.5B, a 497-token
prompt listing 38 objects, and a question about object 25. Each fresh
server handled one request after startup. Both modes enabled flash
attention. The hybrid mode enabled prompt matrix offload at the default
12% share, a 25% attention share, adaptive decode capped at 12%, and Ivy
Bridge kernels. Each hybrid process reported 24 GPU attention operations
and zero retries.

| Mode | Request times (s) | Mean (s) |
|---|---|---:|
| CPU | 16.391, 16.326 | 16.359 |
| Hybrid | 15.886, 15.915 | 15.901 |

Both hybrid requests finished sooner. Mean request time fell by 2.8%.
Prompt processing averaged 15.09 versus 15.57 seconds. Generation took
0.81 versus 0.79 seconds. All four replies matched and contained 13
tokens. This test includes loopback HTTP overhead and excludes model
startup. It measures the combined configuration, so the improvement
cannot be attributed solely to attention or SIMD.

## Reproduce

Follow the [native build instructions](../native/README.md) and save the
0.8 plugin under build/v08. Install the current Python package. With the
model files under .venv/chat run

```sh
BIN=.venv/chat/bin
OLD=build/v08/libggml-helixcore.so
NEW=build/native/libggml-helixcore.so
python native/measure.py .venv/chat/qwen7.gguf --tokens 24 --repeats 1
python native/measure.py .venv/chat/qwen7.gguf --tokens 24 --repeats 1 \
  --native "$NEW" --percent 8 --adaptive --ivy
native/compare.sh "$BIN" "$OLD" "$NEW" .venv/chat/qwen.gguf attention
native/compare.sh "$BIN" "$OLD" "$NEW" .venv/chat/qwen.gguf decode
native/compare.sh "$BIN" "$OLD" "$NEW" .venv/chat/qwen15.gguf decode
python native/long_chat.py .venv/chat/qwen.gguf
```
