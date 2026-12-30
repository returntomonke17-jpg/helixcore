# Token generation on the ThinkPad T431s

HelixCore 0.6, llama.cpp b13815, Intel Core i5-3437U, HD 4000, Mesa i915,
7.6 GiB of usable RAM. We used
[Qwen2.5-1.5B-Instruct Q4_K_M](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/blob/9eadc66189c7641e1ddd226b8267a9119b2ce2d4/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
renamed to qwen15.gguf. The 986,048,768-byte file has SHA256
`1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370`.
Its tied vocabulary projection has 151,936 Q6_K rows of length 1,536.

CPU-only was fastest and used the least memory. Its six measured requests
had a median of **7.73 tokens/s** and ranged from 7.44 to 7.79. The fastest
hybrid median was 1.6% lower, within that variation. Increasing the GPU
share to 16% reduced throughput by 8.8%. Keep decoding on CPU by default.

| Run order | GPU rows | Median tokens/s | Median wall s | Peak RSS MiB | Final RSS MiB | Peak i915 MiB |
|---|---:|---:|---:|---:|---:|---:|
| CPU first | 0 | 7.66 | 7.06 | 1,077.8 | 1,077.8 | — |
| 8% requested | 11,264 | 7.60 | 7.12 | 1,174.6 | 1,152.2 | 28.9 |
| 4% requested | 5,120 | 7.55 | 7.19 | 1,154.2 | 1,149.9 | 13.2 |
| CPU repeat | 0 | 7.79 | 7.03 | 1,077.9 | 1,077.9 | — |
| 16% requested | 23,552 | 7.05 | 7.49 | 1,215.1 | 1,146.4 | 55.1 |

All 20 responses, including warmups, matched for this prompt. Each hybrid
process reported 130 GPU projections including startup work, 129 cache hits
and zero retries. No process swap was observed. Percentages refer only to
the vocabulary projection, rounded down to groups of 1,024 rows. These
results use a larger model than the [earlier benchmarks](native.md), so
use the CPU rows above to judge the effect of offloading.

## Method

Each server used four threads, one slot, a 2,048-token context and the same
48-token chat prompt. We discarded one warmup request and timed three
greedy completions of 32 tokens each with prompt caching disabled and EOS
ignored. Generation speed comes from llama-server's predicted tokens per
second. Wall time includes prompt evaluation and the loopback request.
The 128-column prompt threshold isolates the single-column plugin path.

Peak resident memory uses the server's Linux VmHWM. Final RSS is the
server's resident set after its last request. We sampled DRM client resident
memory from fdinfo every 50 ms during requests, counting each i915 client
once. Shared pages may overlap with RSS, so don't add the two measurements.
The readings exclude the Python client. [Raw runs](decode.json) include
the first response, per-request timings and backend counters.

## Reproduce

After [building the plugin](../native/README.md), run from the checkout
with HelixCore installed and the matching server under `.venv/chat/bin`.

```sh
MODEL=.venv/chat/qwen15.gguf
PLUGIN=build/native/libggml-helixcore.so
python native/measure.py "$MODEL"
for share in 8 4; do
  python native/measure.py "$MODEL" --native "$PLUGIN" --percent "$share"
done
python native/measure.py "$MODEL"
python native/measure.py "$MODEL" --native "$PLUGIN" --percent 16
```
