# Adaptive token generation on the ThinkPad T431s

We used llama.cpp b13815, the i5-3437U with four threads and the HD 4000
through Mesa. Both runs of adaptive chat ended with 12,288 GPU rows, or 8.1%
of Qwen2.5-1.5B's vocabulary. Each process completed 124 hybrid projections
and six CPU probes. All 24 replies including warmups matched on this prompt.
There were no GPU retries or observed process swap.

## Qwen2.5-1.5B-Instruct Q4_K_M chat

We repeated the [0.6 protocol](decode.md) on the same laptop and model.
Each process handled one warmup and three measured 32-token completions.
The table pools individual measurements per configuration and reports
the highest observed memory use across those processes.
[Raw samples in run order](adaptive.json) include the plugin counters.

| Configuration | Measured replies | Median tokens/s | Median wall s | Peak RSS MiB | Peak i915 MiB |
|---|---:|---:|---:|---:|---:|
| CPU only | 6 | 7.71 | 7.084 | 1,077.8 | — |
| 0.6 fixed 8% | 3 | 7.71 | 7.050 | 1,174.7 | 28.9 |
| Packed fixed 8% | 3 | 7.46 | 7.192 | 1,170.7 | 23.9 |
| Packed adaptive, 12% cap | 6 | 7.57 | 7.159 | 1,188.7 | 32.4 |

The 0.6 historical medians were 7.73 CPU and 7.60 fixed 8%. On this rerun,
adaptive trailed CPU by 1.9% and exceeded packed fixed by 1.5%. Small
differences can reflect run variability. The fixed runs both used 11,264
GPU rows. Packing reduced cache payload from 20.625 to 16.5 MiB and sampled
i915 residency by 5 MiB. The adaptive run retained all 17,408 rows of its
25.5 MiB cache to allow later probes. Graphics memory and RSS can overlap.

## Generation without the server

Each llama-bench invocation reports the mean of three 32-token generation
trials. We ran CPU, adaptive, adaptive, CPU for each model. The changes below
compare the averages of the two displayed means for each configuration.
[The logs](adaptive-bench.txt) include reported variation and projection times.

| Model | CPU runs (tokens/s) | Adaptive runs (tokens/s) | Change |
|---|---:|---:|---:|
| Qwen2.5 1.5B Q4_K_M | 7.81, 7.80 | 7.92, 8.06 | +2.4% |
| Qwen2.5 0.5B Q4_K_M | 17.08, 17.07 | 16.93, 16.79 | −1.3% |

Both models selected 12,288 GPU rows. Median projection times during
calibration fell from about 21.4 to 20.3 ms on the 1.5B model and from
12.3 to 11.7 ms on the 0.5B model. Generation also includes all other
layers and scheduling overhead. The small gain on the larger model is
specific to this short test. It did not carry over to the server benchmark.

The 0.5B model has 494 million parameters and Q8_0 vocabulary weights.
An initial probe with the Q6_K-only build stopped at zero GPU operations.
We added Q8_0 support before collecting the smaller model's paired results.
The 1.5B measurements used the Q6_K implementation before that extension.

## Smaller model chat

With the same 48-token prompt, one warmup and three measured requests per
mode, [0.5B chat](adaptive-small.json) reached 16.20 tokens/s adaptive versus
16.02 CPU (+1.1%). Median response time was 3.515 versus 3.559 seconds.
Peak RSS rose to 575.3 from 483.0 MiB. All replies matched within this
model, with zero retries and no observed swap. The gain is within the
variation of these short runs. Both rates were lower than the [earlier
0.5B chat test](native.md), which used a different prompt and output length.

## Reproduction

Use the [native build instructions](../native/README.md). Save the old
plugin from commit 9630242 under build/v06 to compare with the current one.
Run these commands from the checkout with the current Python package
installed. The original fixed packed run preceded a texture unit renumbering
and the addition of the adaptive option.

```sh
MODEL=.venv/chat/qwen15.gguf
PLUGIN=build/native/libggml-helixcore.so
python native/measure.py "$MODEL"
python native/measure.py "$MODEL" --native build/v06/libggml-helixcore.so --percent 8
python native/measure.py "$MODEL" --native "$PLUGIN" --percent 8
python native/measure.py "$MODEL" --native "$PLUGIN" --percent 12 --adaptive
python native/measure.py "$MODEL"
python native/measure.py "$MODEL" --native "$PLUGIN" --percent 12 --adaptive
native/decode-bench.sh .venv/chat/bin "$PLUGIN" "$MODEL"
native/decode-bench.sh .venv/chat/bin "$PLUGIN" .venv/chat/qwen.gguf
python native/measure.py .venv/chat/qwen.gguf
python native/measure.py .venv/chat/qwen.gguf --native "$PLUGIN" --percent 12 --adaptive
```
