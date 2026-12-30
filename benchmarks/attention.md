# Grouped Q8_0 decode on the T431s

HelixCore 0.11 uses the same Core i5-3437U, HD 4000, four CPU threads,
llama.cpp b13815 and [Qwen2.5-7B-Instruct Q4_K_M](ivy.md) as the
[0.10 depth experiment](kv.md#decode-with-2086-tokens-already-cached).
The single slot has a capacity of 4,096 tokens with Q8_0 keys and values.

A separate CPU server processed the 2,087-token prompt and saved a slot
snapshot. Setup work overlapped that initial prefill, which is excluded
from all results. Each fresh server restored the same snapshot before
each request, reused 2,086 tokens and processed one new prompt token.
Each row averages two timed requests after one warmup. All requests
forced 24 greedy output tokens. Wall time excludes snapshot restore.
Peak process RSS includes mapped files. No sampled process swap or
native retries were observed.

[First run in table order](attention.json)

| Mode | Decode tokens/s | Mean request s | Peak RSS GiB |
|---|---:|---:|---:|
| Stock llama.cpp CPU | 1.472 | 16.32 | 4.56 |
| Direct Q4_K CPU | 1.627 | 14.76 | 4.56 |
| Direct Q4_K CPU + grouped KV | 1.806 | 13.30 | 4.56 |
| Direct Q4_K + Ivy + adaptive GPU + grouped KV | 1.832 | 13.11 | 4.69 |
| Direct Q4_K + Ivy + adaptive GPU | 1.649 | 14.56 | 4.69 |

Enabling grouped attention improved decode by 11.0% with the packed
CPU kernel and 11.1% with adaptive vocabulary scoring. The fastest row
improved on the earlier 0.10 adaptive result of 1.608 tokens/s by 13.9%.
Use the adjacent controls for direct comparisons. The 0.10 stock CPU
baseline was 1.471 tokens/s.

The grouped CPU kernel ran 2,016 times per enabled server, including
warmup. The adaptive configuration with grouped KV selected 8,192 HD
4000 rows and made 71 GPU vocabulary calls. Attention stayed on CPU.
All direct Q4_K runs returned the same text with and without the new
kernel. Stock ggml followed a different continuation after “a cube”,
as previously observed. This test does not establish quality equivalence.

The native tests compare 64- and 128-wide inputs with ggml CPU using
28 query heads, four KV heads, 2,304 interleaved cache rows, internal
mask holes, finite bias values and a masked tail. Maximum absolute
error was below 1.5e-8 on these inputs. The 128-wide case repeats with
new tensors to exercise plan reuse.

See [launch flags and reproduction steps](../native/README.md#grouped-q8_0-attention-during-generation).

## Reverse-order check

The [repeat](attention-reverse.json) ran adaptive scoring first at 1.840
tokens/s and packed CPU second at 1.806 tokens/s. Across four timed
requests per grouped mode the means were 1.836 and 1.806 respectively,
compared with 1.472 for stock CPU in the initial comparison. However,
the scheduler chose zero GPU rows after ten probes in the repeat.
The adaptive mode also enables the Ivy Bridge vocabulary kernel. These
runs do not isolate an independent GPU speedup. This is one prompt on
one machine. Repeat with `--reverse-pair --restore PATH` in place of
`--direct-kv` in the depth script command above, using the same snapshot.
