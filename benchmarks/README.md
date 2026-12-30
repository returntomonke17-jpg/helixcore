# ThinkPad T431s attention timings

HelixCore 0.3.0 on a Core i5-3437U with two physical cores, Intel HD 4000,
7.6 GiB usable RAM, Ubuntu 26.04, i915, Mesa 26.2.4, Python 3.14, NumPy 2.6.0
and ModernGL 5.13.0. The laptop was plugged in. OpenCL was absent.

| Tokens | CPU ms | iGPU ms | Selected ms | GPU rows | Latency reduction vs faster solo device |
|---:|---:|---:|---:|---:|---:|
| 256 | 1.19 | 2.77 | 1.19 | 0 | 0% |
| 512 | 2.75 | 7.69 | 2.91 | 128 | −5.7% |
| 1024 | 10.06 | 26.26 | 8.62 | 256 | 14.4% |
| 2048 | 40.67 | 59.35 | 36.64 | 512 | 9.9% |
| 4096 | 178.51 | 138.93 | 115.69 | 2048 | 16.7% |

Each size uses one FP32 attention head of width 64. The tuner tried up to
two CPU workers and various GPU row counts in shuffled order. All five
selected plans used two CPU workers. Medians use seven new random inputs
after a warmup. Times include host transfers and readback, excluding plan
creation, tuning, input generation and validation. The largest absolute
difference from the tiled reference across the held-out runs was below
0.000001. [Raw timings and calibration trials](t431s.json) include the
selected plan under `fastest` and its independent timing under `held_out_ms`.

The 512-token choice lost its calibration advantage on fresh inputs.
Use zero GPU rows for consistently small jobs when overhead matters.
Clock speed, temperature and other workloads can change the winning split.
These are attention timings, not end-to-end model performance.

Run from the installed virtual environment on the ThinkPad.

```sh
for n in 256 512 1024 2048 4096; do
    OPENBLAS_NUM_THREADS=1 helixcore tune-bench --size "$n" --repeats 7
done
```

## Model benchmarks

[HelixCore 0.4 measurements](t431s-models.json) from the same ThinkPad.
Timing varies with system load and processor clocks.

### Diffusion transformer

Two transformer blocks, two heads of width 64, 2×2 latent patches, timestep
conditioning, adaptive layer normalization and a 512-wide GELU feed-forward
layer. The test times one forward pass with seeded synthetic weights. Each
reported median uses seven new inputs after warmup, including projections,
attention transfers, feed-forward layers and output reconstruction. It excludes
model setup and compilation. No image sampler or pretrained checkpoint is involved.

| Latent side | Tokens | CPU ms | 25% GPU ms | 50% GPU ms | 100% GPU ms |
|---:|---:|---:|---:|---:|---:|
| 32 | 256 | 13.68 | 15.53 | 20.33 | 24.81 |
| 64 | 1,024 | 74.57 | 75.98 | 94.51 | 131.37 |
| 96 | 2,304 | 299.70 | 261.82 | 222.63 | 295.06 |

Percentages refer to attention query rows. Other layers run on CPU. The
largest absolute output difference from CPU was below 0.000003. The
`dit*` entries are earlier runs before tiling and parallelizing the feed-forward
layers. The table uses the final `optimized*` entries.

```sh
for side in 32 64 96; do
    OPENBLAS_NUM_THREADS=1 helixcore dit-bench --side "$side" --repeats 7
done
```

### Chat

llama.cpp build b13815, CPU only, Q4_K_M GGUFs. Median decode tokens per
second from the server over three calls after warmup. One prompt, greedy
sampling, maximum 48 generated tokens. Qwen hit the length cap. Decode rates
exclude model loading and prompt processing. The tool probe ran separately
once per thread count with a 96-token limit.

| Model | 1 thread | 2 threads | 4 threads | Correct camera call |
|---|---:|---:|---:|---:|
| SmolLM2 135M Instruct | 37.7 | 53.0 | 68.3 | 0/3 |
| Qwen2.5 0.5B Instruct | 10.5 | 19.4 | 22.4 | 3/3 |

The 4-thread Qwen measurement was repeated in isolation after an earlier
run overlapped a DiT experiment. The table uses the isolated run.

```sh
helixcore chat-bench path/to/model.gguf --server path/to/llama-server --threads 1 2 4
```

See [installation and model links](../INTEGRATION.md).

## Native ggml backend

[See the 0.5 measurements](native.md) for CPU and hybrid prompt processing,
chat comparisons with 0.4, MiniLM, SmolVLM and the 27-format recovery test.
