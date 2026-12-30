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
              "".join(f"Object {i} is a cube with six square faces.\n" for i in range(1, args.objects + 1)))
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
    if args.compare_splits:
        modes = args.compare_splits
    for mode in modes:
        hybrid = mode.startswith("hybrid") or mode in ("previous", "adaptive", "fixed")
        direct_kv = mode.endswith("+kv") or (bool(args.compare_splits) and mode != "cpu")
        plugin = args.previous if mode == "previous" else args.native
        percent = (8 if mode == "previous" else args.percent) if hybrid else 0
        lead = args.cpu_lead if hybrid and mode != "previous" else 0
        rows = args.q4_rows if mode in ("hidden", "fixed", "adaptive") else 0
        client = ChatServer(args.model, server=args.server, context=4096, threads=4,
                            kv_cache="q8_0", prompt_cache_mib=0, request_timeout=1800,
                            native=None if mode == "cpu" else plugin,
                            direct_q4=mode != "cpu", q4_rows=rows, direct_kv=direct_kv,
                            decode_percent=percent, cpu_lead=lead,
                            ivy=hybrid or mode in ("ivy", "hidden"), adaptive=hybrid and mode != "fixed",
                            min_batch=2048)
        if args.compare_splits:
            client.env["HELIX_CACHE_MB"] = str(args.cache_mib)
        if mode == "cpu":
            client.env.pop("GGML_BACKEND_PATH", None)
        client.args.extend(["--slot-save-path", str(directory)])
        runs = []
        with client.running():
            if not results and not args.restore:
                seed = client.complete([{"role": "user", "content": prefix + question}],
                                       max_tokens=1, cache_prompt=True, seed=42)
                if seed["timings"]["prompt_n"] <= 2048:
                    raise RuntimeError("short seed")
                snapshot(client, directory, "save")
                if args.save:
                    with args.save.open("xb") as out, (directory / "prefix.bin").open("rb") as src:
                        shutil.copyfileobj(src, out)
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
        if args.compare_splits and mode != "cpu" and not client.stats["ivy_calls"]:
            raise RuntimeError("Ivy vocabulary kernel was not used")
        if mode == "ivy" and client.stats["steady_cpu"] != client.stats["ivy_calls"]:
            raise RuntimeError("CPU control did not stay on CPU")
        if mode == "fixed" and client.stats["steady_gpu"] != client.stats["ivy_calls"]:
            raise RuntimeError("fixed GPU split did not run on every projection")
        if lead and not client.stats["lead_calls"]:
            raise RuntimeError("staggered submission did not run")
        if bool(rows) != bool(client.stats["hidden_calls"]):
            raise RuntimeError("unexpected Q4_K GPU activity")
        results.append(dict(mode=mode, q4_rows=rows, cpu_lead=lead, percent=percent, warmup=runs[0], samples=runs[1:], native=client.stats))
        print(mode, [r["timings"]["predicted_per_second"] for r in runs], file=sys.stderr)
    return dict(context=4096, kv_cache="q8_0", objects=args.objects,
                cache_mib=args.cache_mib if args.compare_splits else None,
                seed_timings=seed["timings"] if seed else None, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--native", required=True)
    parser.add_argument("--server", default=".venv/chat/bin/llama-server")
    parser.add_argument("--direct-kv", action="store_true", help="Also compare Q8_0 grouped attention")
    parser.add_argument("--reverse-pair", action="store_true",
                        help="Repeat the grouped KV pair in reverse order from a saved prefix")
    parser.add_argument("--restore", type=Path, help="Trusted snapshot of this exact model and prompt")
    parser.add_argument("--objects", type=int, default=164)
    parser.add_argument("--compare-splits", nargs="+", choices=["cpu", "ivy", "hidden", "adaptive", "fixed", "previous"])
    parser.add_argument("--q4-rows", type=int, default=0)
    parser.add_argument("--cpu-lead", type=int, default=0)
    parser.add_argument("--percent", type=int, default=8)
    parser.add_argument("--cache-mib", type=int, default=128)
    parser.add_argument("--previous", help="0.11 plugin for the previous 8 percent adaptive profile")
    parser.add_argument("--save", type=Path, help="Save a new trusted prefix file for repeated tests")
    args = parser.parse_args()
    modes = args.compare_splits or []
    if ("hidden" in modes and not args.q4_rows) or (args.q4_rows and not {"hidden","fixed","adaptive"}.intersection(modes)):
        parser.error("use --q4-rows with --compare-splits hidden, fixed or adaptive")
    if not 0 <= args.cpu_lead <= 75:
        parser.error("CPU lead must be 0..75")
    if args.save and args.restore:
        parser.error("choose either --save or --restore")
    if not 164 <= args.objects <= 300 or not 1 <= args.percent <= 50 or not 1 <= args.cache_mib <= 512:
        parser.error("require 164..300 objects, 1..50 percent and 1..512 MiB")
    if args.compare_splits:
        if args.reverse_pair or args.direct_kv:
            parser.error("split comparisons already select their own kernels")
        if "previous" in args.compare_splits and not args.previous:
            parser.error("previous requires --previous")
    if args.reverse_pair and not args.restore:
        parser.error("--reverse-pair requires --restore")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(args, Path(tmp)), indent=2))
