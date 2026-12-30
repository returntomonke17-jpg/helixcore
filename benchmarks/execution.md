# Persistent execution and token latency on the T431s

HelixCore 0.8 uses one reusable CPU plan per split, queues pixel readback
before the CPU starts its rows, and times consecutive vocabulary projections.
[Implementation and controls](../native/README.md#single-token-generation)
describe how the scheduler attributes and filters those intervals.

## Chat with llama-server

Same laptop (Core i5-3437U, Intel HD 4000, Mesa), llama.cpp b13815, four
threads, 2,048-token context, Qwen2.5 Instruct Q4_K_M GGUFs and
[fixed 48-token prompt](decode.md) as the previous comparison. One warmup,
then three greedy 32-token completions per process with no prompt cache.
The plugin used a 12% ceiling and adaptive scheduling. Each CPU baseline
ran without the plugin. All amounts are for the server process.

| Model | Build | Median tokens/s | Median wall s | Peak RSS MiB |
|---|---|---:|---:|---:|
| 1.5B | CPU before 0.7 | 7.79 | 7.007 | 1,077.8 |
| 1.5B | 0.7 rerun | 7.70 | 7.036 | 1,188.9 |
| 1.5B | 0.8 | 7.36 | 7.258 | 1,188.6 |
| 1.5B | CPU after 0.8 | 7.33 | 7.254 | 1,077.9 |
| 0.5B | CPU before 0.7 | 16.01 | 3.530 | 483.0 |
| 0.5B | 0.7 rerun | 16.10 | 3.506 | 575.2 |
| 0.5B | 0.8 | 15.84 | 3.568 | 575.1 |
| 0.5B | CPU after 0.8 | 16.01 | 3.527 | 483.3 |

Compared with its adjacent CPU run, 0.8 decoded 0.4% faster on 1.5B and
1.0% slower on 0.5B. Neither median request finished faster. CPU throughput
varied more than the 1.5B difference between modes. The [original 0.7
chat results](adaptive.md) were 7.57 and 16.20 tokens/s respectively.
Both 0.8 medians were lower. Short samples on one laptop do not establish
a consistent gain. CPU-only remains the default.

[Chat samples](execution.json) are keyed by run. The suffix Sm indicates
0.5B. The old and final entries refer to 0.7 and 0.8, respectively. Both
0.8 processes selected 12,288 rows and reused 126 of 130 CPU plans. Each
made 127 hybrid projections and three CPU probes. Host collection including
the copy averaged 0.140 ms on 1.5B and 0.164 ms on 0.5B. There is no equivalent
0.7 counter. All responses matched within each model. There were no plugin
retries or observed server swap. The 0.8 plugin added about 111 and 92 MiB
of peak RSS over each corresponding CPU run.

## Generation without the server

The [paired llama-bench logs](execution-bench.txt) use CPU, adaptive,
adaptive, CPU order for each model. Each displayed run is the mean of
three 32-token generation trials. The last column compares the averages
of the displayed pairs.

| Model | CPU runs (tokens/s) | 0.8 runs (tokens/s) | Change |
|---|---:|---:|---:|
| 1.5B | 7.84, 7.91 | 8.08, 7.76 | +0.6% |
| 0.5B | 16.42, 16.64 | 16.88, 16.66 | +1.5% |

The 1.5B runs selected 8,192 and 12,288 GPU rows respectively. The
smaller model picked 12,288 in one run and CPU in the other after probing.
The [0.7 generation means](adaptive.md) were 7.99 and 16.86 tokens/s.
The 0.8 means were 7.92 and 16.77. Both CPU baselines also moved, and
individual runs show enough variation to obscure these small differences.

### Worker affinity

We repeated the same paired benchmark with `OMP_PROC_BIND=close` and
`OMP_PLACES=threads` on both paths. The [affinity logs](execution-affinity.txt)
show 1.5B at 7.95 and 8.04 tokens/s adaptive versus 8.01 and 7.94 CPU
(+0.3% on average). On 0.5B adaptive reached 16.97 and 16.69 versus
17.06 and 17.19 CPU (−1.7%). We left worker affinity at the host default.

## Investigation

[Development runs](execution-pilot.json) used the new execution plans and
readback with a preliminary 96-interval hold. With background memory polling
disabled, 1.5B reached 7.91 versus 7.83 CPU and 0.5B reached 15.18 versus
16.45 CPU. Removing the sampler did not consistently resolve the slowdown.
These runs preceded the 256-interval hold, early retesting and CPU tie
preference. They are excluded from the 0.8 results.

## Reproduce

Follow the [build instructions](../native/README.md) and save the plugin
from commit acb6294 in build/v07. Install the current Python package.
For each model, run the CPU and 0.7 commands together, then the 0.8 and CPU
commands together. The direct benchmark reverses the order automatically.

```sh
MODEL=.venv/chat/qwen15.gguf  # also repeat with .venv/chat/qwen.gguf
PLUGIN=build/native/libggml-helixcore.so
python native/measure.py "$MODEL"
python native/measure.py "$MODEL" --native build/v07/libggml-helixcore.so --percent 12 --adaptive
python native/measure.py "$MODEL" --native "$PLUGIN" --percent 12 --adaptive
python native/measure.py "$MODEL"
native/decode-bench.sh .venv/chat/bin "$PLUGIN" "$MODEL"
```

For a separate timing trial add `--timing-only` to both measurement
commands. It reads the kernel's peak RSS after the last request without
periodically scanning process and DRM statistics.
