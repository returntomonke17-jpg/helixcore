# Native ggml measurements on the ThinkPad T431s

HelixCore 0.5 with llama.cpp b13815, Core i5-3437U, four CPU threads, Intel HD 4000
and Mesa EGL. All runs were local to the laptop. The plugin requested 12% of
the output channels on GPU, rounded down to groups of four, and a 128 MiB
per-backend cache. [Raw measurements](native.json) include individual prompt
samples, chat replies and native counters.

## Prompt processing

Mean tokens/s from three llama-bench repetitions with warmup. Larger is faster.
At 512 tokens the hybrid path improved throughput on both models. At 128 the
difference was small and favored CPU alone. These are short tests on one laptop.

| Model | Prompt | CPU | CPU + HD 4000 | Change |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 128 | 144.24 | 142.01 | −1.5% |
| SmolLM2 135M | 512 | 134.28 | 139.31 | +3.7% |
| Qwen2.5 0.5B | 128 | 46.20 | 46.09 | −0.2% |
| Qwen2.5 0.5B | 512 | 43.11 | 46.50 | +7.9% |

The table uses the repeated SmolLM2 CPU measurements because the first
samples had high variance. It uses the isolated Qwen hybrid 512 run because
a separate test overlapped the first measurement. Both runs are retained
in the JSON. Frequency scaling and background load can affect comparisons.

## Chat comparison with 0.4

We reused [the 0.4 prompt and models](README.md#chat), one warmup and three
timed completions. The native test lowered the threshold to 16 tokens so the
short prompt triggered offload. Median decode rates use llama-server timing.
The end-to-end median includes the HTTP request, prompt and returned reply.
The cache was warm and the prompt cache was disabled.

| Model | 0.4 decode t/s | New CPU t/s | Native run t/s | CPU response | Native response |
|---|---:|---:|---:|---:|---:|
| SmolLM2 135M Q4_K_M | 68.3 | 67.24 | 69.68 | 0.976 s | 0.946 s |
| Qwen2.5 0.5B Q4_K_M | 22.4 | 22.70 | 22.80 | 3.135 s | 3.176 s |

Single-token decoding ran on CPU in all columns. The small rate differences
do not establish a GPU decoding speedup. The short prompt took 343 vs 378 ms
on SmolLM2 and 1,045 vs 1,107 ms on Qwen, CPU vs hybrid. The default minimum
is 128 tokens. Forcing offload even at one token reduced SmolLM2 to 4.45 t/s
in a separate llama-bench tg8 test with two repetitions. It recorded 3,570
hybrid multiplications and 3,360 cache hits. Leave this mode off for normal chat.

Hybrid replies differed slightly from CPU replies. Qwen hit the 48-token cap.
Qwen passed the single camera tool probe and SmolLM2 failed it in both modes.
The hybrid servers reported 1,035 and 825 hybrid multiplications respectively
for SmolLM2 and Qwen, including warmup and the probe. Neither retried on CPU.

## Other architectures and reliability

- [MiniLM-L6-v2 F16](https://huggingface.co/Mozilla/all-MiniLM-L6-v2-GGUF)
  returned three 384-component embeddings. Maximum absolute difference against
  CPU was 0.0000363. The plugin reported 36 hybrid products.
- [SmolVLM 256M Q8_0 and matching projector](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF)
  identified a synthetic red image correctly in both runs. The process reported
  621 hybrid products. These probes used a 16-token threshold. They are
  compatibility checks, not model quality evaluations.
- The [native suite](../native/check.c) compares against a double-precision
  dot product of the decoded weights and original FP32 activations. It checks
  relative RMS error below 0.001% for F32 and 2% for other types. The suite
  repeats with changed weights, then with identical cached weights. It passed
  with real GPU execution and again with Mesa software rendering forced to
  trigger CPU recovery. A forced fallback on SmolLM2 also returned a valid
  chat reply with zero hybrid products and one CPU retry.
- Tested weight types were F32, F16, BF16, Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, MXFP4, TQ1_0, TQ2_0, IQ4_NL, IQ4_XS,
  IQ2_S, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ1_S and IQ1_M. These matrix tests
  do not imply full model testing in each format.

## Reproduction

Follow the [native build guide](../native/README.md). From the configured
ThinkPad checkout with the virtual environment active, run

```sh
BIN="$PWD/.venv/chat/bin"
PLUGIN="$PWD/build/native/libggml-helixcore.so"
export LD_LIBRARY_PATH="$BIN"
unset GGML_BACKEND_PATH
for model in .venv/chat/smol.gguf .venv/chat/qwen.gguf; do
    "$BIN/llama-bench" -m "$model" -p 128,512 -n 0 -r 3 -t 4 -ngl 0
    GGML_BACKEND_PATH="$PLUGIN" "$BIN/llama-bench" -m "$model" -p 128,512 -n 0 -r 3 -t 4 -ngl 0
    helixcore chat-bench "$model" --server "$BIN/llama-server" --threads 4
    helixcore chat-bench "$model" --server "$BIN/llama-server" --threads 4 --native "$PLUGIN" --min-batch 16
done
python examples/native_models.py
```
