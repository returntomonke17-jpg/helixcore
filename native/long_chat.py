"""Compare full prompt and decode on one repeated, deterministic chat task."""
import argparse
import json
import time

from helixcore.chat import ChatServer


def compare(model, server, plugin):
    prompt = ("Each entry describes a separate object.\n" +
              "".join(f"Object {i} is a cube with six square faces.\n" for i in range(1, 39)) +
              "What shape is object 25? Answer in a short sentence.")
    runs = []
    for hybrid in (False, True, True, False):
        options = dict(native=plugin, ivy=True, attention_percent=25,
                       decode_percent=12, adaptive=True) if hybrid else {}
        client = ChatServer(model, server=server, context=2048, threads=4, **options)
        if not hybrid:
            client.env.pop("GGML_BACKEND_PATH", None)
            client.args.extend(["-fa", "on"])
        with client.running():
            start = time.monotonic()
            result = client.complete([{"role": "user", "content": prompt}], max_tokens=24,
                                     seed=42, cache_prompt=False)
            elapsed = time.monotonic() - start
        if hybrid:
            stats = client.stats
            if (stats["retries"] or not stats["attn_calls"] or not stats["ivy_calls"]
                    or not stats["vectors"] or stats["matmuls"] <= stats["vectors"]):
                raise RuntimeError(f"Missing hybrid work or CPU retry: {stats}")
        runs.append(dict(hybrid=hybrid, seconds=elapsed, timings=result["timings"],
                         reply=result["choices"][0]["message"]["content"], native=client.stats))
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--server", default=".venv/chat/bin/llama-server")
    parser.add_argument("--plugin", default="build/native/libggml-helixcore.so")
    args = parser.parse_args()
    print(json.dumps(compare(args.model, args.server, args.plugin), indent=2))
