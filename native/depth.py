"""Compare decode at the same real KV depth using llama-server slot snapshots."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import urllib.request

from helixcore.chat import ChatServer
from measure import sample


def snapshot(client, directory, action):
    request = urllib.request.Request(client.url + "/slots/0?action=" + action,
                                     json.dumps({"filename": "prefix.bin"}).encode(),
                                     {"Content-Type": "application/json"})
    with client.http.open(request, timeout=120) as response:
        result = json.load(response)
    if not (directory / "prefix.bin").stat().st_size or "error" in result:
        raise RuntimeError(result)


def run(args, directory):
    prefix = ("The project codename is Amber Finch. Keep it for the final question.\n" +
              "".join(f"Object {i} is a cube with six square faces.\n" for i in range(1, 165)))
    question = "Explain how to make a simple 3D mesh of a cube, step by step."
    results = []
    seed = None
    if args.restore:
        shutil.copyfile(args.restore, directory / "prefix.bin")
    modes = ("cpu", "hybrid", "packed")
    if args.direct_kv:
        modes = ("cpu", "packed", "packed+kv", "hybrid+kv", "hybrid")
    if args.reverse_pair:
        modes = ("hybrid+kv", "packed+kv")
    for mode in modes:
        hybrid = mode.startswith("hybrid")
        direct_kv = mode.endswith("+kv")
        client = ChatServer(args.model, server=args.server, context=4096, threads=4,
                            kv_cache="q8_0", prompt_cache_mib=0, request_timeout=1800,
                            native=None if mode == "cpu" else args.native,
                            direct_q4=mode != "cpu", direct_kv=direct_kv,
                            decode_percent=8 if hybrid else 0,
                            ivy=hybrid, adaptive=hybrid, min_batch=2048)
        if mode == "cpu":
            client.env.pop("GGML_BACKEND_PATH", None)
        client.args.extend(["--slot-save-path", str(directory)])
        runs = []
        with client.running():
            if mode == "cpu" and not args.restore:
                seed = client.complete([{"role": "user", "content": prefix + question}],
                                       max_tokens=1, cache_prompt=True, seed=42)
                if seed["timings"]["prompt_n"] <= 2048:
                    raise RuntimeError("short seed")
                snapshot(client, directory, "save")
            for _ in range(3):
                snapshot(client, directory, "restore")
                start = time.monotonic()
                reply = client.complete([{"role": "user", "content": prefix + question}],
                                        cache_prompt=True, max_tokens=24, ignore_eos=True, seed=42)
                elapsed = time.monotonic() - start
                timings = reply["timings"]
                if (timings["cache_n"] <= 2048 or timings["prompt_n"] != 1 or
                        timings["predicted_n"] != 24):
                    raise RuntimeError(timings)
                runs.append(dict(seconds=elapsed, timings=timings, memory_kib=sample(client.pid),
                                 text=reply["choices"][0]["message"]["content"]))
        if mode != "cpu" and (not client.stats.get("q4_calls") or client.stats.get("retries")
                              or bool(client.stats.get("vectors")) != hybrid
                              or bool(client.stats.get("kv_calls")) != direct_kv):
            raise RuntimeError(client.stats)
        results.append(dict(mode=mode, warmup=runs[0], samples=runs[1:], native=client.stats))
        print(mode, [r["timings"]["predicted_per_second"] for r in runs], file=sys.stderr)
    return dict(context=4096, kv_cache="q8_0", seed_timings=seed["timings"] if seed else None, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--native", required=True)
    parser.add_argument("--server", default=".venv/chat/bin/llama-server")
    parser.add_argument("--direct-kv", action="store_true", help="Also compare Q8_0 grouped attention")
    parser.add_argument("--reverse-pair", action="store_true",
                        help="Repeat the grouped KV pair in reverse order from a saved prefix")
    parser.add_argument("--restore", type=Path, help="Trusted snapshot of this exact model and prompt")
    args = parser.parse_args()
    if args.reverse_pair and not args.restore:
        parser.error("--reverse-pair requires --restore")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(args, Path(tmp)), indent=2))
