"""Exercise real prompt occupancy and same-slot KV reuse on one local chat server."""
import argparse
import json
import time

from helixcore.chat import ChatServer, KV_FORMATS
from measure import sample


def probe(args):
    prefix = ("The project codename is Amber Finch. Keep it for the final question.\n" +
              "".join(f"Object {i} is a cube with six square faces.\n" for i in range(1, 165)))
    questions = ["What is the project codename? Answer with only its two words.",
                 "What shape is object 120? Reply with one word."]
    client = ChatServer(args.model, server=args.server, threads=4, context=args.context,
                        kv_cache=args.kv_cache, prompt_cache_mib=0, request_timeout=1800,
                        native=args.native, decode_percent=8 if args.native else 0,
                        ivy=bool(args.native), adaptive=bool(args.native))
    if not args.native:
        client.env.pop("GGML_BACKEND_PATH", None)
    runs = []
    with client.running():
        for question in questions:
            start = time.monotonic()
            response = client.complete([{"role": "user", "content": prefix + question}],
                                       seed=42, max_tokens=16, cache_prompt=True)
            timings = response["timings"]
            runs.append(dict(seconds=time.monotonic()-start, question=question,
                             reply=response["choices"][0]["message"]["content"],
                             timings=timings, memory_kib=sample(client.pid)))
            if not runs[0]["timings"]["prompt_n"] > 2048:
                raise RuntimeError("prompt did not exceed 2048 tokens")
    return dict(context=args.context, kv_cache=args.kv_cache, runs=runs, native=client.stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--native")
    parser.add_argument("--server", default=".venv/chat/bin/llama-server")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--kv-cache", choices=KV_FORMATS, default="q8_0")
    print(json.dumps(probe(parser.parse_args()), indent=2))
