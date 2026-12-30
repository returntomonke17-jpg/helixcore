# Q4_K hidden-layer decoding on Intel HD 4000

**Keep optimized CPU decoding for this laptop.** At 1,024 GPU rows,
0.15 trailed paired CPU by 2.1% at the short prefix and 1.0% at the
long one. Relative to the published 0.14 vocabulary split, the new
hybrid result fell 1.5% at the short prefix and rose 1.1% at the long
one. The CPU controls also moved between sessions. Two timed requests
per configuration cannot establish a repeatable speedup.

## Generation speed

| Run | Rows per matrix on GPU | Tokens/s at 2,086 cached | Tokens/s at 3,594 cached |
|---|---:|---:|---:|
| [Published 0.14 CPU](overlap.md), small pair | 0 | 1.794 | 1.661 |
| Published 0.14 vocabulary split | 0 | 1.793 | 1.634 |
| old, 0.14 CPU rerun | 0 | 1.786 | 1.641 |
| old, 0.14 vocabulary rerun | 0 | 1.786 | 1.627 |
| cpu, first CPU control | 0 | 1.781 | 1.639 |
| first, separate draws | 512 | 1.739 | 1.621 |
| pair, combined draws | 512 | 1.785 | 1.633 |
| row, full row per fragment | 512 | 1.764 | 1.657 |
| wide, CPU control | 0 | 1.799 | 1.627 |
| wide, full row per fragment | 1,024 | 1.800 | 1.650 |
| final, 0.15 CPU control | 0 | 1.805 | 1.669 |
| final, 0.15 paired with precise arithmetic | 1,024 | 1.767 | 1.653 |
| more, 0.15 CPU control | 0 | 1.784 | 1.661 |
| more, 0.15 paired with precise arithmetic | 1,536 | 1.616 | 1.506 |

The wide prototype and final run used opposite launch orders at
each depth. The final and more runs use the release shader. The
first CPU control used the early prototype with GPU scoring off.

## Time and memory

| GPU rows | Cache payload MiB | Sampled i915 MiB, short / long | Mean collection ms per pair, short / long |
|---|---:|---:|---:|
| 1,024 | 122.50 | 170.62 / 170.61 | 0.051 / 0.052 |
| 1,536 | 183.75 | 226.79 / 226.79 | 2.092 / 2.120 |

At 1,024 rows, cached submission and collection together took about
0.35 ms per pair. Across 28 layers that amounts to about 9.7 ms per
decode step. At 1,536 rows the CPU finished its part well before
readback completed. Collection includes mapping, checking and copying
the data. These figures do not measure GPU compute time directly.

## What changed

Earlier hybrid runs used the GPU for vocabulary scoring during generation.
This experiment keeps vocabulary scoring on the Ivy Bridge CPU and sends
a prefix of each large Q4_K expansion matrix to the GPU. The CPU still
computes most rows. Each 256-weight block uses 128 bytes of four-bit
codes plus 32 bytes of expanded metadata on the GPU. The CPU reads the
original 144-byte blocks.

The first prototype submitted separate gate and up jobs. Pairing adjacent
matrices with a shared input cut submissions from 4,036 to 2,018 per
server launch. Each pair shares activation quantization, input upload,
draw and readback. The HD 4000 worked on all 56 expansion matrices.
The first two prototypes returned one float per 256 weights and added
the partials on the CPU. At the longer prefix their greedy continuation
differed from CPU. They are included to show the development process.

The release shader keeps four lanes of products and four lanes of
minimum corrections in the same order as the Ivy kernel. It returns
one float per row. For a 3,584-wide matrix that reduces the transfer
from 14 floats to one. The numerical tests check the full output of
two distinct matrices, including zero blocks, tied extrema and changed
activation and output buffers.

### Numerical checks

In the wide prototype, the short continuation changed from “corners”
to “points”. The shader used the same lane layout as the CPU, but the
driver could still reassociate arithmetic. We checked this with a
second synthetic matrix whose rows reverse the first matrix. This
places each GPU-computed row on the CPU in the other matrix.

On the ThinkPad we also compiled the paired check with K = 3,584,
M = 16,384 and a 90 MiB ggml arena. With 1,024 GPU rows per matrix
the maximum absolute differences over three input vectors were
3.81e-6, 3.81e-6 and 5.72e-6. With the GLSL `precise` qualifier they
were all zero. The shader requests this qualifier where
`GL_ARB_gpu_shader5` is available. Other drivers and inputs may differ.

The 24 requests across the final and more comparisons produced identical
text within each depth. All 8,072 paired GPU dispatches in those runs
completed without a backend retry. Peak server RSS reached 4.63 GiB
with hidden offload and 4.56 GiB on CPU. Server swap was zero at
the sampling points.

## Method

The [raw results](hidden.json) are ordered by launch time. We tested
over SSH on a Linux ThinkPad T431s with an i5-3437U, HD 4000 and 8 GB RAM.
The [model](ivy.md) is Qwen2.5-7B-Instruct Q4_K_M with llama.cpp b13815.
Each server used four CPU threads, 4,096 context cells, grouped Q8_0 KV
attention, direct Q4_K, Ivy CPU vocabulary kernels and a 128 MiB weight
cache budget except for the more runs, which allowed 224 MiB. The 0.14 hybrid control additionally used an 8% GPU
vocabulary share and a 20% CPU lead.

Each launch restored the same saved prefix before each of three
24-token requests. S and L denote 2,086 and 3,594 cached tokens.
Reported rates average the last two llama.cpp decode rates, excluding
warmup, slot restoration, model loading and initial GPU packing.
Timers for cached GPU work exclude first uploads and include warmup.
Server RSS and i915 residency can overlap on shared memory.

## Reproduce

Build the [native plugin](../native/README.md) at 59151c0 and at 0.15,
install the current Python package and [prepare both snapshots](distribution.md#reproducing-the-tests).
Set OLD and NEW to the respective libraries. Run in Bash from the
repository root.

```bash
run_hidden() {
    local plugin="$1" depth="$2" rows="$3" snapshot=short.bin
    local budget=128
    shift 3
    if [ "$rows" = 1536 ]; then budget=224; fi
    if [ "$depth" = 280 ]; then snapshot=long.bin; fi
    python native/depth.py .venv/chat/qwen7.gguf --native "$plugin" \
        --restore "$snapshot" --objects "$depth" --percent 8 \
        --cache-mib "$budget" --cpu-lead 20 --q4-rows "$rows" --compare-splits "$@"
}
run_hidden "$OLD" 164 0 ivy fixed
run_hidden "$OLD" 280 0 fixed ivy
run_hidden "$NEW" 280 1024 ivy hidden
run_hidden "$NEW" 164 1024 hidden ivy
run_hidden "$NEW" 164 1536 ivy hidden
run_hidden "$NEW" 280 1536 hidden ivy
```

The old runs used the 0.14 launcher. The new launcher also reports
zero-valued hidden counters with the old binary. The intermediate
prototypes are recorded in the data only. The hidden mode ignores
vocabulary percentage and CPU lead. The fixed mode uses both.
