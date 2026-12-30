# Integrating HelixCore

## Local chat for desktop apps

Install HelixCore with `python -m pip install .` from this checkout.
The chat commands require a local GGUF and a separate [llama.cpp server](https://github.com/ggml-org/llama.cpp/releases/tag/b13815).
Use a build supporting your CPU. The tested Ubuntu x64 archive includes an
Ivy Bridge backend. Keep its shared libraries beside the executable.

We tested [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF)
and [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF).
Model and runtime files are separate downloads subject to their own licenses.
Use Qwen for the camera example. SmolLM2 failed the tool probe.

On the configured T431s, the following commands use the existing installation.
On another system, substitute the executable and model paths.

```sh
cd ~/helixcore
source .venv/bin/activate
server=.venv/chat/bin/llama-server
model=.venv/chat/qwen.gguf
python examples/local_chat.py "$model" --server "$server" --threads 4
helixcore serve "$model" --server "$server" --threads 4 --port 1234
```

The example launches and stops its own server. The last command runs a
foreground server until Ctrl+C. It binds only to loopback with one slot,
4,096 context tokens by default and no API key. Only use trusted clients
on the same machine. These commands use llama.cpp's CPU backend. To split matrix products across
the CPU and iGPU, add `--native build/native/libggml-helixcore.so` after
[building the native plugin](native/README.md). The native guide also covers
embedding and multimodal endpoints.

For clients with an OpenAI-compatible custom endpoint, including ISOSculpt
builds that expose this setting, use these values.

| Setting | Value |
|---|---|
| Full chat URL | `http://127.0.0.1:1234/v1/chat/completions` |
| Base URL if the client appends the route | `http://127.0.0.1:1234/v1` |
| Model | `helixcore` |
| API key | Leave blank |

If the app runs on another computer, forward port 1234 over SSH to
the ThinkPad's loopback address. Keep the local server bound to loopback.

```sh
ssh -N -L 127.0.0.1:1234:127.0.0.1:1234 user@thinkpad
```

Example request from a second terminal on the client machine

```sh
curl -sS http://127.0.0.1:1234/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"helixcore","messages":[{"role":"user","content":"What is a cube?"}],"max_tokens":96}'
```

[The Python example](examples/local_chat.py) checks a plain response and a
single `set_view_mode` tool schema. It never executes the tool. This exercises
the protocol only. A complete ISOSculpt session with the full tool catalog,
scene context and actual CAD actions has yet to be tested. Review tool
arguments before applying changes. Small models can return incorrect actions.

## In-process attention for NumPy and PyTorch

Install `python -m pip install ".[gl,torch]"` or use an existing PyTorch
installation with the gl extra. [Run the PyTorch example](examples/torch_attention.py)
with `OPENBLAS_NUM_THREADS=1 python examples/torch_attention.py`.
Calibrate on one representative head outside the inference loop. Call
`plan.batched(q, k, v)` for NumPy or `plan.torch_sdpa(q, k, v)` for
CPU FP32 PyTorch tensors shaped [batch, heads, tokens, width]. Both return
a new output. Reuse the same plan on its owning thread.

Only unmasked, noncausal inference with standard scaling, no dropout and no
gradients is supported. Keep the original implementation for causal language
models, attention masks, training, grouped query attention or other dtypes.
There is no global PyTorch patch. The caller opts in at the attention call.
