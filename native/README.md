# Native ggml backend for Linux

HelixCore registers an out-of-tree ggml accelerator. The ggml scheduler can
assign it dense matrix products from a GGUF model. Each eligible product
runs on both processors. The host's CPU backend handles the rest of the graph.

This version targets the shared-library [llama.cpp b13815 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13815)
on Linux x86-64. It checks ggml API 3 and commit 68ce80193. The plugin uses
internal ggml structures. Recheck them and rerun the tests when porting to a
different build. An incompatible plugin can be rejected while the CPU server
still runs. Check the counters below.

## Build

Use a C11 compiler, Mesa EGL and desktop OpenGL development headers. On
Ubuntu these are provided by build-essential, libegl-dev and libgl-dev.
The CPU plugin and ggml shared libraries must stay beside llama-server.
Extract the Ubuntu x64 archive from the linked release and set BIN to its
directory containing the executables. From the HelixCore checkout run

```sh
git clone --depth 1 --branch b13815 https://github.com/ggml-org/llama.cpp.git ../llama-b13815
BIN=/path/to/llama-b13815
native/build.sh ../llama-b13815 "$BIN"
native/test.sh "$BIN"
```

The Python wheel supplies the launcher. Build the native library separately.
On the configured ThinkPad it is already in `~/helixcore/build/native`, and
the matching server is in `~/helixcore/.venv/chat/bin`. The build there uses
a private Zig C compiler and locally extracted Ubuntu development headers.
No system driver changes are needed on that machine.

## Run

```sh
cd ~/helixcore
source .venv/bin/activate
BIN="$PWD/.venv/chat/bin"
PLUGIN="$PWD/build/native/libggml-helixcore.so"
helixcore serve .venv/chat/qwen.gguf --server "$BIN/llama-server" --threads 4 --native "$PLUGIN"
```

The default server accepts chat on loopback at
`http://127.0.0.1:1234/v1/chat/completions`. For a short prompt that
exercises both processors, pass `--min-batch 16`. To use the plugin outside
Python, supply it to a compatible llama.cpp executable directly.

```sh
LD_LIBRARY_PATH="$BIN" GGML_BACKEND_PATH="$PLUGIN" \
  "$BIN/llama-bench" -m .venv/chat/smol.gguf -ngl 0 -t 4 -p 128,512 -n 0 -r 3
```

Keep operation offloading enabled. The accelerator uses CPU-accessible
buffers, so it works with zero GPU layers. Look for a `helixcore: hybrid`
line and a positive `matmuls` count on exit. A loaded plugin alone does
not prove execution. Counts cover the process lifetime, including warmup
and any tool probes. `helixcore chat-bench` also reports these statistics.

| Launcher flag | Environment for direct llama.cpp | Default | Meaning |
|---|---|---:|---|
| `--gpu-percent` | `HELIX_GPU_PERCENT` | 12 | Requested fraction of output channels, 1–95%, aligned to four and capped by staging space |
| `--decode-percent` | `HELIX_DECODE_PERCENT` | 0 | Requested percentage of Q6_K or Q8_0 vocabulary rows on the GPU, 0–50% |
| `--ivy` | `HELIX_IVY` | 0 | Use Ivy Bridge CPU kernels for eligible vocabulary rows, including CPU-only controls |
| `--attention-percent` | `HELIX_ATTN_PERCENT` | 0 | GPU query share for supported masked prefill attention, 0–50% |
| `--adaptive` | `HELIX_ADAPTIVE` | 0 | Probe CPU and hybrid splits up to the requested decode share (1 enables) |
| `--min-batch` | `HELIX_MIN_BATCH` | 128 | Minimum prompt token columns per multiplication, 1–2048 |
| Inherited | `HELIX_CACHE_MB` | 128 | MiB budget per backend for weight snapshots and texture payloads, 0–512 |

Keep short batches on the CPU for lower overhead. The threshold applies to
the actual tensor, which may differ from the total context length. A setting
of 1 includes eligible single-token operations and can be much slower.
The cache is additional to the model, KV cache, CPU scratch space, graphics
driver overhead and temporary textures. Set its budget to zero to disable it.

## Single-token generation

To enable the experimental decoder on the tested 1.5B model, keep the
prompt threshold at 128 and use a separate decode share.

```sh
helixcore serve .venv/chat/qwen15.gguf --server "$BIN/llama-server" \
  --threads 4 --context 2048 --native "$PLUGIN" --decode-percent 12 --adaptive
```

Look for `helixcore: vector` with the actual GPU row count. The exit
counter `vectors` counts successful single-column operations, including
warmup and final prompt projections. It is a subset of `matmuls`.
The `cpu_vectors` counter tracks scheduled CPU-only projections separately
from retries. The `selected_rows` counter gives the last winning GPU row count
(zero before the first decision or when CPU wins). See the
[token latency measurements](../benchmarks/execution.md).

The first projection warms up the shaders and cache at the requested share.
With adaptive mode enabled, HelixCore compares CPU-only with half, three
quarters and all of the allocated GPU rows, rounded to distinct groups of
1,024. It interleaves three samples per candidate. Each `interval` log line
shows the median microseconds per candidate and the selected GPU row count.

For a single sequence the time between vocabulary projection starts covers
the previous projection, readback, sampling, and the next transformer pass.
This approximates token latency inside the server. It does not measure
delivery to a streaming client. The plugin excludes gaps over three times
the running interval estimate and breaks the timing sequence on prompt
matrix operations it handles. Short pauses or unrelated work can still
affect a decision.

HelixCore starts with the lowest median token interval. When readback
takes more than 5% of projection time, the scheduler prefers a candidate
with less exposed waiting if its median token time is within 1% of the
fastest. When the token advantage over CPU is at most 0.5%, a GPU split
must also save over 5% on the projection, stay within the readback limit
and avoid increasing the CPU token interval.

The scheduler holds the decision for up to 256 intervals. Eight consecutive
intervals more than 5% slower than the winning median trigger a new sweep.
It also retests after four consecutive projections with readback above
5% and token times at least as high as the CPU calibration median. These thresholds are heuristics.
Selecting zero GPU rows keeps
the plugin and cache loaded. Omit `--native` for the plain CPU baseline.

For each split the plugin reuses a ggml execution plan for the CPU rows,
rebinding activation and output buffers each call. Thread count changes
invalidate the plans. A reusable OpenGL pixel buffer queues GPU readback
before CPU computation. Mapping it afterward synchronizes the results.
`plan_hits` counts reused plans, `gaps` counts discarded long intervals,
and `submit_us` and `collect_us` give cumulative submission and collection
time. Collection includes the host copy. It cannot isolate GPU time.

`steady_gpu` and `steady_cpu` count successful vocabulary projections
outside adaptive warmup and probing. Fixed modes count every successful
projection. These counters cover the entire server lifetime, including
model warmup. `projection_us` totals the elapsed vocabulary work, including
probes, and excludes initial weight packing. The `projection medians_us`
and `readback medians_us` logs give the per-split medians in microseconds.
The Python statistics expose them as `projections_us` and `readback_us`. Compare
with `--ivy --decode-percent 0` to keep the same CPU kernel and avoid
allocating the output texture. Keep `--min-batch 2048` for the short
decode comparison to avoid prompt offload. See the
[matched T431s runs](../benchmarks/distribution.md).

The GPU scores a prefix of the vocabulary while the CPU scores the remaining
tokens. For Q6_K, each 256-weight block uses twelve RGBA32UI texels for
codes, one for sixteen signed subscales stored with a bias of 128, and one
R16F texel for the original block multiplier. This preserves the 210-byte
GGUF payload. One fragment evaluates the block and writes a single FP32
partial sum. Q8_0 retains four signed codes per texel, the original half
scales and 64-element partial dot products. Both paths round activation
blocks to the corresponding ggml grid and reduce partials to logits.
See [the 0.13 bandwidth comparison](../benchmarks/bandwidth.md).
Small floating-point differences can still affect sampling.

This path requires immutable Q6_K or Q8_0 `output.weight` or `token_embd.weight`,
16,384–1,048,576 vocabulary rows and a hidden size of 256–8,192 divisible
by 256 for Q6_K or by 64 for Q8_0. Check the output tensor type even for a Q4_K_M file. Use one model
per backend lifetime and restart before changing weights. The packed cache
uses the weight address and shape and cannot detect in-place edits.
The GPU share rounds down to groups of 1,024 rows with a minimum of one
group, subject to texture limits and half the cache budget. A zero cache
budget disables this path. The remaining half is reserved for prompt weights
when decoding is enabled. The entire requested capacity stays cached even
when a smaller split wins. Other output types stay on CPU at default thresholds.

## Large-model example on the T431s

The [tested 7B file](../benchmarks/ivy.md) is already on the test laptop
as `.venv/chat/qwen7.gguf`. Use the launcher and paths from the Run section.

```sh
helixcore serve .venv/chat/qwen7.gguf --server "$BIN/llama-server" \
  --threads 4 --context 2048 --native "$PLUGIN" --decode-percent 8 --adaptive --ivy
```

## Sustained HD 4000 scoring

For the tested 7B model, this configuration assigns the HD 4000 the first
5,120 vocabulary rows on every eligible decode, leaving the remainder
to the Ivy Bridge CPU. The default 128 MiB plugin cache budget suffices.
The fixed percentage omits adaptive probes and can still fall back on
GPU failure.

```sh
helixcore serve .venv/chat/qwen7.gguf --server "$BIN/llama-server" \
  --threads 4 --context 4096 --kv-cache q8_0 --prompt-cache-mib 0 \
  --native "$PLUGIN" --direct-q4 --direct-kv --ivy --min-batch 2048 \
  --decode-percent 4
```

Use `--decode-percent 0` for the matched CPU vocabulary control. For
the 0.13 adaptive test replace the last line with
`--decode-percent 16 --adaptive`. This tests CPU and three GPU shares.
The scheduler can choose CPU while keeping the full cache allocated.
Compare total token latency on your own machine.

## Staggering GPU submission

To try the [0.14 overlap test](../benchmarks/overlap.md), change the last
line of the command above to `--decode-percent 12 --cpu-lead 10`.
For an immediate launch use `--decode-percent 12` alone. For CPU only
remove both flags. The Python argument is `cpu_lead`, and the plugin
environment variable is `HELIX_CPU_LEAD`.

The lead percentage (0–75, default 0) applies to the CPU portion of the
vocabulary projection after assigning GPU rows. It requires `--ivy` and
a positive GPU share. On Ivy-capable CPUs the first phase scores whole
256-row tiles, rounded down. The backend then queues the GPU prefix and
runs the remaining CPU tiles using the same graph and quantized input.
Both phases write directly into their final row ranges. No worker sleeps
to create the delay. CPU probes, direct Q4_K and standard ggml fallback
use a single CPU phase. With adaptive mode the same lead percentage
applies to each hybrid candidate.

`lead_calls` counts nonempty first phases and `lead_us` measures the
cumulative time before the deferred GL call once the CPU plan is ready.
This time is included in `projection_us` and excluded from `submit_us`.
A long lead can leave too little CPU work to hide GPU latency. Check
`collect_us` and compare whole-token rates before enabling it.

## Ivy Bridge CPU kernels

Use `--ivy` alone for CPU vocabulary scoring or add `--decode-percent 8` for a GPU split with the experimental
Q6_K and Q8_0 dot products. The plugin checks SSSE3, SSE4.1, AVX, F16C
and operating system vector state support at runtime. An unsupported
CPU retains the standard ggml CPU path. No AVX2 instructions are required.

The CPU workers take 256-row tiles from a shared counter. They read the
original quantized weights directly, sharing one quantized activation
vector across threads and the GPU upload. For Q6_K the CPU computes the
offset correction from sums over groups of 16 activation codes. The
`ivy_calls` count includes adaptive probes with all rows on CPU. For a
stock CPU comparison omit the plugin entirely.

## GPU attention for prompts

The launcher enables llama.cpp flash attention when `--attention-percent`
is nonzero. For direct llama.cpp use `-fa on` with `HELIX_ATTN_PERCENT`.
To isolate attention from the prompt matrix and decode paths try

```sh
helixcore serve .venv/chat/qwen.gguf --native "$PLUGIN" --server "$BIN/llama-server" \
  --threads 4 --min-batch 2048 --attention-percent 25
```

The native path accepts single-sequence `GGML_OP_FLASH_ATTN_EXT` with
64- or 128-wide FP32 queries, matching FP16 keys and values, and a shared
contiguous FP16 mask. It supports grouped-query attention. It requires
64–2,048 queries, up to 2,048 keys in multiples of four, and no sinks,
indexed rows, additional bias or soft cap. Other shapes and single-token
attention stay with the host. This setting is independent of vocabulary
offload and the prompt matrix threshold.

The GPU computes a prefix of the queries while ggml CPU handles the rest.
The shader uses each KV head across its query group. Only groups of four
trailing keys masked to negative infinity for every GPU query are omitted
from the upload. The score texture is limited to 4,194,304 FP32 elements.
The prefix may be reduced to fit texture limits. Key and value uploads
are per operation. `kv_bytes` and `kv_skipped` track submitted and omitted KV
payloads, excluding queries, masks, scratch, readback and CPU memory traffic.
`attn_calls` counts completed GPU operations and `attn_rows` sums the
offloaded query positions across layers. Recoverable errors retry on CPU.

See the [ThinkPad comparison](../benchmarks/ivy.md) before enabling either
option. The Python attention implementation is separate.

## Model coverage

- Chat and text generation use the model support and tokenizer in llama.cpp.
- To serve mean-pooled text embeddings add `--embeddings` with an encoder GGUF.
  Use `/v1/embeddings` or `ChatServer(..., embeddings=True).embed(["text"])`.
- For a compatible vision-language model add `--mmproj path/to/projector.gguf`.
  Use the matching projector and the OpenAI-compatible multimodal messages format.
  A positive count shows hybrid work in the process, not necessarily the projector.
- [The model probe](../examples/native_models.py) compares both paths. The
  model directory must contain bin/llama-server, MiniLM renamed to minilm.gguf
  and both Q8_0 SmolVLM files with their original names. See
  [ThinkPad results](../benchmarks/native.md) for model links.

The general prompt path accepts contiguous 2-D GGML_OP_MUL_MAT with FP32 activations and
output, CPU-supported weights that are FP32 or have a ggml float converter,
and no extra scaling tensors or special hints. Inner and output dimensions
must be multiples of four from 32 to 16,384. Input and output activations
each have a 4,194,304-element limit and weights a 16,777,216-element limit.
The scheduler retains other kernels, shapes, routed experts and formats on
its usual backends. This cannot add an architecture, modality or file format
missing from the host. The Python DiT and PyTorch paths remain independent.

## Execution and recovery

The prompt shader computes four tokens by four channels per fragment. The backend
uploads a portion of the weights decoded into FP32, flushes the graphics
queue, runs the other channels with ggml CPU kernels, then interleaves the
results. Quantized CPU dot products and GPU FP32 dot products can differ.
Greedy replies can change even with a fixed seed. Cached prompt weights are compared
byte for byte before reuse. Cache misses beyond budget use transient textures.

The first dispatch checks the hardware renderer and runs a known matrix
through the shader. Recoverable GL errors, unavailable hardware, staging
allocation failures and nonfinite GPU output disable the GPU for that backend
and retry the entire operation on CPU. The native test suite also forces
Mesa software rendering to verify recovery. It checks 27 weight formats,
odd token counts, prompt weight mutation, cache reuse and CPU-only scheduling.
It checks three changing decode inputs against ggml CPU logits (absolute
error below 0.0001) and a dequantized reference (relative RMS below 2%).

The foreground `helixcore serve` launcher restarts once without the plugin
after common native fault signals. It cannot restore an interrupted request,
prevent driver hangs or guarantee successful execution under memory pressure.
The benchmark and Python context manager report failures rather than hiding
them with a process restart. Use trusted models and native libraries.

## Quantized KV storage and packed Q4_K

For Qwen2.5-7B-Instruct, this starts a single slot with an 8,192-token
capacity. The 240 MiB tensor budget selects Q8_0 for both keys and values.

```sh
helixcore serve .venv/chat/qwen7.gguf --server "$BIN/llama-server" \
  --threads 4 --context 8192 --kv-budget-mib 240 --prompt-cache-mib 0 \
  --native "$PLUGIN" --decode-percent 8 --adaptive --ivy
```

`--kv-budget-mib` reads up to 1 MiB of little-endian GGUF v2/v3 metadata
before the tokenizer for standard dense Qwen2 models. It rounds the context
up to 256 cells and picks the first preset that fits, in table order.
It fails before launch if none fit or the layout is unsupported.
These estimates cover KV tensors alone. Leave room for model weights,
workspace, driver allocations and the operating system.

| Explicit `--kv-cache` | Keys | Values | 4,096 cells | 8,192 cells |
|---|---|---|---:|---:|
| f16 (default) | F16 | F16 | 224 MiB | 448 MiB |
| q8_0 | Q8_0 | Q8_0 | 119 MiB | 238 MiB |
| mixed | Q8_0 | Q4_0 | 91 MiB | 182 MiB |
| q4_0 | Q4_0 | Q4_0 | 63 MiB | 126 MiB |

For another architecture choose an explicit preset supported by the model
and llama.cpp. Quantized presets enable llama.cpp flash attention, can
affect output quality, and cannot be combined with the F16-only
`--attention-percent` shader. GPU vocabulary scoring remains available.
`--prompt-cache-mib 0` disables llama.cpp's separate saved-prompt RAM
cache. A live slot can still reuse its shared prefix with `cache_prompt`.
Allow long HTTP timeouts for uncached prompts on older machines.

Add `--direct-q4` (or set `HELIX_DIRECT_Q4=1` for the plugin directly)
to test a separate CPU kernel for one-token dense Q4_K projections.
It reads the packed six-bit scales, minima and four-bit weights in place.
Each input is quantized once per operation to Q8_K codes with sums for
32-element groups. Workers share the codes and take 32 or 128 rows per
tile. The plugin retains up to eight shape-specific execution plans and
reports `q4_calls` separately from `ivy_calls`. The same Ivy Bridge
instruction checks apply. The kernel requires contiguous host weights
and input widths divisible by 256, up to 32,768. Unsupported operations
stay with the existing scheduler. The Q4_K weight switch is independent
of KV precision and the Q6_K vocabulary split.

See the [T431s measurements and commands](../benchmarks/kv.md).

## Experimental Q4_K hidden layers on OpenGL

For the [7B hidden-layer experiment](../benchmarks/hidden.md), start with
the CPU control and add `--q4-rows 1024` to give the GPU the first 1,024
rows of each eligible matrix. Keep vocabulary scoring on the CPU to
isolate the effect.

```sh
helixcore serve .venv/chat/qwen7.gguf --server "$BIN/llama-server" \
  --threads 4 --context 4096 --kv-cache q8_0 --prompt-cache-mib 0 \
  --native "$PLUGIN" --direct-q4 --direct-kv --ivy --min-batch 2048 \
  --q4-rows 1024
```

The Python option is `q4_rows`, and the native option is
`HELIX_Q4_ROWS` (0–2,048, default 0). This requires direct Q4_K and
**immutable weights for the lifetime of the backend**. Recreate the
backend before replacing a model or modifying its weights in place.
The GPU path accepts input widths up to 8,192 and at least 16,384
output rows. Adjacent equal-size projections with the same input can
share one GPU dispatch. The CPU processes the rest of the rows while
the shader computes a full output row per fragment, accumulating four
lanes for products and four for minimum corrections. The CPU maps a
pixel buffer containing one float per GPU row.

The cache holds up to 128 textures within the shared weight budget.
Enabling vocabulary offload reserves half the budget for that path.
Uncached matrices run on the CPU when the budget fills. A GPU error or
nonfinite GPU result disables hidden offload and retries the full
projection on the CPU. Small rounding differences can change sampled
text.

`hidden_calls` counts completed GPU dispatches, `hidden_pairs` counts
those handling two matrices, and `hidden_count` counts cache entries.
`hidden_bytes` tracks weight payload before driver padding. The timers
`hidden_us`, `hidden_submit_us` and `hidden_wait_us` total elapsed,
submission and collection microseconds for cache hits. Collection
includes synchronization and output copies. Divide by
`hidden_calls - hidden_count` for per-dispatch means on successful runs.

## Grouped Q8_0 attention during generation

With the plugin loaded, add `--direct-kv --kv-cache q8_0` for single-token
CPU attention. A budget selecting Q8_0 also works. For example, on the T431s

```sh
helixcore serve .venv/chat/qwen7.gguf --server "$BIN/llama-server" \
  --threads 4 --context 4096 --kv-cache q8_0 --prompt-cache-mib 0 \
  --native "$PLUGIN" --direct-q4 --direct-kv --min-batch 2048
```

To test GPU vocabulary scoring too, append `--decode-percent 8 --adaptive --ivy`.
The GPU prompt attention shader still requires F16. Direct llama.cpp users
can set `HELIX_DIRECT_KV=1` and pass `-fa on -ctk q8_0 -ctv q8_0`.
Check for positive `kv_calls` in the plugin's final log. The older
`attn_calls` counter counts GPU prompt operations.

The CPU kernel assigns each KV head to one worker and reuses each decoded
value across its query group. It skips negative-infinity mask entries and
maintains the softmax incrementally. It keeps a reusable ggml execution
plan and binds the current tensors on every call. It uses the Ivy Bridge
instruction checks above. Supported inputs are single-sequence F32 queries,
Q8_0 keys and values of width 64 or 128, up to 64 query heads with up to
eight queries per KV head, and a shared F16 mask over 256–65,536 rows.
Bias tensors, attention sinks, soft caps, indexed rows and other layouts
stay with ggml. A nonfinite result triggers a full CPU retry. Different
floating-point reduction orders can change greedy text. This is opt-in.

Reproduce the [depth comparison](../benchmarks/attention.md) with

```sh
python native/depth.py .venv/chat/qwen7.gguf --native "$PLUGIN" --direct-kv
```

The script creates and removes a temporary slot snapshot. To skip initial
prefill when repeating the experiment, `--restore PATH` accepts a trusted
llama-server slot snapshot from the same build, model, prompt and settings.
