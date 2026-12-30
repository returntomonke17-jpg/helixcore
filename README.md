# HelixCore 0.15

**Local AI inference for older laptops with integrated graphics.**

**Project credit — ISOSculpt Foundation**

HelixCore runs FP32 tensor operations on the CPU and can share attention
work with an integrated GPU through desktop OpenGL. We tested it on a
ThinkPad T431s with an Intel Core i5-3437U, Intel HD 4000 and 8 GB of RAM.
The OpenGL backend works over SSH without OpenCL.

| If you want to… | Start here |
|---|---|
| Run llama.cpp on CPU and iGPU | [Native ggml backend](native/README.md) · [ThinkPad measurements](benchmarks/native.md) |
| Split attention across CPU and iGPU | [Hybrid attention example](examples/hybrid.py) |
| Use a PyTorch inference pipeline | [PyTorch adapter](examples/torch_attention.py) |
| Run a local GGUF chat model | [llama.cpp and desktop integration](INTEGRATION.md) |
| Measure a small diffusion transformer | [DiT and chat benchmarks](benchmarks/README.md#model-benchmarks) |

On the T431s, a two-block DiT with 2,304 tokens took **223 ms** per forward
pass with half the attention rows on the iGPU, compared with **300 ms** on
CPU alone. Smaller inputs favored CPU execution. This test uses seeded
weights.

The optional Linux **ggml backend** splits eligible llama.cpp matrix
multiplications between the CPU and the iGPU. We've tested text generation,
embeddings and a vision-language request on the HD 4000. Single-token decoding
uses the CPU by default. The plugin requires llama.cpp b13815.

**Q4_K hidden layers on the HD 4000.** The GPU can now score part of
the large gate and up matrices during token generation. HelixCore
batches adjacent projections that share an input. With 1,024 GPU rows
per matrix, Qwen2.5-7B reached 1.767 and 1.653 tokens/s at 2,086 and
3,594 cached tokens. Optimized CPU reached 1.805 and 1.669. Hidden
offload is experimental and disabled by default. See [the benchmarks](benchmarks/hidden.md)
and [how to run it](native/README.md#experimental-q4_k-hidden-layers-on-opengl).

**CPU and GPU overlap in 0.14.** The native backend can score part of the CPU
rows before submitting the GPU work. With Qwen2.5-7B on the T431s,
`--ivy --decode-percent 8 --cpu-lead 20` matched CPU throughput within
0.1% at 2,086 cached tokens and trailed by 1.6% at 3,594. CPU decoding
remains the default. See [the measured tradeoffs](benchmarks/overlap.md)
and [how to tune submission](native/README.md#staggering-gpu-submission).

**Smaller HD 4000 weight cache in 0.13.** For Qwen2.5-7B, the new Q6_K layout
reduced sampled i915 resident memory from 74.94 to 60.69 MiB at a fixed
12% vocabulary share. Adaptive mode now measures how long the CPU waits
for GPU output. [Matched tests at two cache depths](benchmarks/bandwidth.md)
show lower memory use and mixed effects on generation speed.

**Earlier 0.12 results.** A fixed 4% vocabulary split used
the GPU on all 148 projections across two T431s runs. It reached 1.835
tokens/s with 2,086 tokens cached and 1.670 with 3,594 cached. Matching
Ivy CPU runs averaged 1.816 and 1.676. The GPU stayed active, with no
consistent speed advantage. See [the full comparison](benchmarks/distribution.md)
and [the launch command](native/README.md#sustained-hd-4000-scoring).

**Longer conversations on the T431s.** With 2,086 tokens already cached,
grouped Q8_0 attention raised Qwen2.5-7B decode from 1.63 to 1.81
tokens/s on the packed CPU path in the first comparison. Stock llama.cpp
reached 1.47. The kernel is opt-in. See [the 7B results](benchmarks/attention.md)
and [how to use `--direct-kv`](native/README.md#grouped-q8_0-attention-during-generation).

**7B on an 8 GB ThinkPad.** At 8,192-token capacity, the packed
Q4_K CPU kernel with adaptive HD 4000 scoring reached **1.99 tokens/s**
versus **1.83** for stock CPU on Qwen2.5-7B-Instruct Q4_K_M. The three
short-prompt runs per mode used Q8_0 KV. Peak server RSS was 4.81 GiB
and 4.68 GiB respectively. A separate direct CPU run also reached 1.99
tokens/s. See [cache and kernel measurements](benchmarks/kv.md)
and [how to enable the experimental paths](native/README.md#quantized-kv-storage-and-packed-q4_k).

**Quantized SDXL Turbo** generated a 512×512 image in 103 seconds on
the same laptop in a [separate CPU test](benchmarks/sdxl.md).

[The Ivy Bridge benchmarks](benchmarks/ivy.md) compare the 0.9 SIMD
kernels and GPU prompt attention against CPU-only and the
[0.8 backend](benchmarks/execution.md). On 0.5B and 1.5B, decode averaged
3.2% and 1.3% above the 0.8 reruns but remained slightly behind CPU-only.
With a 497-token prompt on 0.5B, the combined path cut average request
time from 16.36 to 15.90 seconds in two runs per mode.
Both options are experimental. See the [native guide](native/README.md)
for `--ivy`, `--adaptive` and `--attention-percent`.

## First run on a ThinkPad T431s

The T431s can use its Intel HD 4000 with the Linux i915 kernel driver and
Mesa EGL. HelixCore renders to floating-point textures with GLSL 3.30 fragment
shaders. This works over SSH with no desktop session, OpenCL or compute shaders.
The user must have access to the render device under /dev/dri.

On the configured ThinkPad, run these commands from the shell.

```sh
cd ~/helixcore
source .venv/bin/activate
helixcore doctor
python examples/digits.py opengl
OPENBLAS_NUM_THREADS=1 helixcore dit-bench --side 64
OPENBLAS_NUM_THREADS=1 helixcore tune-bench --size 1024 --repeats 7
OPENBLAS_NUM_THREADS=1 python examples/hybrid.py
```

For a fresh install use 64-bit Python 3.9–3.14 with venv and pip available.
From the source directory on Linux or macOS run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[gl]"
helixcore doctor
```

The base install needs only NumPy. The optional `gl` extra supplies ModernGL,
and `gpu` supplies PyOpenCL. Neither installs a system graphics driver.
Use `Device("opengl")` to require OpenGL. Known software renderers such as
llvmpipe are rejected. Each matrix occupies a single texture. The maximum
dimension on the tested HD 4000 is 16,384 per axis, subject to available memory.
The general OpenGL path renders 128 query rows per tile.

## Sharing attention between the CPU and Intel graphics

Use a reusable plan for many calls of the same shape. Run with
`OPENBLAS_NUM_THREADS=1` on this ThinkPad so each CPU worker uses one BLAS
thread. Set it before importing NumPy. HelixCore leaves system settings alone.

```python
import numpy as np
import helixcore as hc

d = hc.Device("opengl")
rng = np.random.default_rng(43)
q, k, v = rng.standard_normal((3, 1024, 64), dtype=np.float32)
plan = hc.AttentionPlan.tune(d, q, k, v, repeats=5)
print(plan.rows, plan.workers)
# New values, same shapes
q, k, v = rng.standard_normal((3, 1024, 64), dtype=np.float32)
y = plan(q, k, v)
```

Calibration tests up to 13 schedules and checks each against NumPy. It can
cost many times more than a single inference. For one-off calls with a known
split, construct `hc.AttentionPlan(d, q, k, v, gpu_rows=256, workers=2)`
directly. Zero GPU rows forces CPU execution. Use the plan serially on the
thread that created the device. The packed path submits the first rows to
OpenGL, processes the remaining rows on one or two CPU workers, then reads
back the GPU output. Both processors need all keys and values.

The optimized shaders require FP32 width 64 for queries, keys and values,
a multiple of 64 keys and a multiple of four GPU rows. They reuse textures,
compute 4×4 matrix tiles and cap each score tile at 2,097,152 entries.
Calibration holds scratch space for several splits before dropping the losers.
Other shapes use the general OpenGL path. Existing `Tensor.attend` and
`split_attention` calls retain their original behavior. The plan API is
for single-head, unmasked attention with NumPy inputs and output.

### ThinkPad measurements

See [measured timings and reproduction instructions](benchmarks/README.md).
The `bench` command measures a complete residual block, `split-bench` measures
the original one-off API, and `tune-bench` measures reusable attention plans.
Their timings cover different operations.

## Write a model

```python
import helixcore as hc

d = hc.Device("auto")
x = d.tensor([[1, 2], [3, 4]])
w = d.tensor([[1, -1, 2], [0, 1, 1]])
bias = d.tensor([[0, 0, -1]])
h = x.linear(w, bias, relu=True)
print(h.softmax().numpy())
print(h.attend(h, h).numpy())
```

- `auto` tries OpenCL, then OpenGL, then CPU. It checks small computations
  on GPU before selecting a backend. It falls
  back on initialization exceptions. Use `Device("opencl", index=0)` to require
  an OpenCL GPU. Select the faster device explicitly for your workload. Native driver
  crashes, hangs and errors after initialization are outside automatic fallback.
- Matrices are nonempty, row-major FP32. Use `@`, `+`, `*`, `.relu()`,
  `.rms_norm()`, `.softmax()`, `.linear()` and `.attend()`. Addition and
  multiplication accept a single row on the right. Keep tensors on one Device.
  GPU operations queue in order. Call `.numpy()` to download a copy or
  `d.synchronize()` to wait. Use one Device per calling thread.
- Attention is unmasked, single-head, with shapes [queries, depth],
  [keys, depth], [keys, channels]. It avoids a full queries × keys score matrix.
  Computation still scales with queries × keys. The GPU keeps 64 scores per
  group and repeats dot products for each 64-channel output block. On CPU
  `hc.attention(q, k, v, tile=128, out=dest)` also accepts NumPy memory maps.
  Use separate storage for the result. For 4096 × 4096 scores, a dense FP32
  matrix would take 64 MiB. A 128 × 128 score tile takes 64 KiB excluding other
  working arrays, input and output.
- `packed, scales = hc.Linear8.pack(weights)` takes FP32 [input, output]
  weights. `layer = hc.Linear8(d, packed, scales)` then computes `layer(x)`.
  Storage is one byte per weight plus four bytes per output column. Packing
  is lossy. Validate accuracy on your own data. Save both arrays with
  `np.save` and load with `np.load(path, mmap_mode="r")` to avoid retaining
  the original FP32 model. CPU reads weights in blocks of up to 128 columns.
  GPU copies the packed array into a single buffer.

## Add a kernel

```python
import numpy as np
import helixcore as hc

d = hc.Device()
square = d.compile("""
__kernel void square(__global const float *a, __global float *out) {
    int i = get_global_id(0);
    out[i] = a[i] * a[i];
}
""", "square", np.square, glsl="readAt(a,x,y)*readAt(a,x,y)")
print(square(d.tensor([[2, 3]])).numpy())
```

The optional GLSL expression uses up to three input textures a, b and c.
Read them with readAt(texture,x,y), where x is column and y is row.
If glsl is omitted on OpenGL, custom maps use the NumPy callback with host
transfers. All built-in tensor operations have native OpenGL implementations.

Custom maps receive same-shaped read-only inputs followed by one output.
One work item runs per element. Supply a shape-preserving NumPy function for CPU.
Only compile trusted code. Kernel arguments and bounds are the author's responsibility.

## Scope and tests

This is an inference prototype. It does not implement CUDA binary compatibility,
PyTorch dispatch, autograd or a general model loader. [Microsoft TRELLIS](https://github.com/microsoft/TRELLIS)
requires an NVIDIA GPU with at least 16 GB. A port would need model weight
loading, additional operators including sparse 3D operations, replacements for
CUDA extensions and a memory plan for each stage.

An independent optional OpenCV utility can benchmark trusted single-input,
single-output FP32 ONNX graphs. Install `python -m pip install ".[onnx]"` then run
`helixcore run model.onnx input.npy result.npy --backend cpu`.
Supply a preprocessed tensor in model layout. The result file is replaced on success.
Omit the backend flag to also try OpenCV's OpenCL target. OpenCV may execute
layers on CPU. Its device support is separate from HelixCore's tensor kernels.
Each candidate runs in a subprocess with a default 300-second timeout.

```sh
python -m pip install -e ".[dev,gpu,gl]"
python -m unittest discover -s tests -v
```

Set HELIX_REQUIRE_GL=1 to require OpenGL or HELIX_REQUIRE_GPU=1 to
require OpenCL. Otherwise unavailable GPU backends skip their tests.
