"""Time fixed-length GGUF chat generation and sample Linux resident memory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import threading
import time

from helixcore.chat import ChatServer, KV_FORMATS


def sample(pid):
    root = Path("/proc") / str(pid)
    stats = {}
    for line in (root / "status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("VmHWM", "VmRSS", "VmSwap", "RssAnon", "RssFile"):
            stats[key] = int(value.split()[0])
    # Render nodes may expose the same DRM client through several file descriptors.
    clients = {}
    for fd in (root / "fdinfo").iterdir():
        try:
            fields = dict(s.split(":", 1) for s in fd.read_text().splitlines() if ":" in s)
        except FileNotFoundError:
            continue
        if fields.get("drm-driver", "").strip() != "i915":
            continue
        regions = [v.split() for k, v in fields.items() if k.startswith("drm-resident-")]
        if regions:
            units = {"B": 1, "bytes": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}
            clients[fields["drm-client-id"]] = sum(
                int(v[0]) * (units[v[1]] if len(v) > 1 else 1) for v in regions
            ) // 1024
    if clients:
        stats["i915_resident"] = sum(clients.values())
    return stats


def measure(args):
    client = ChatServer(args.model, server=args.server, native=args.native, threads=args.threads,
                        port=args.port, context=args.context,
                        direct_q4=args.direct_q4, direct_kv=args.direct_kv, kv_cache=args.kv_cache, kv_budget_mib=args.kv_budget_mib,
                        prompt_cache_mib=args.prompt_cache_mib, decode_percent=args.percent, adaptive=args.adaptive,
                        ivy=args.ivy, attention_percent=args.attention_percent)
    if not args.native:
        client.env.pop("GGML_BACKEND_PATH", None)
    times, peaks, replies = [], {}, []
    with client.running() as server:
        stop = threading.Event()

        def monitor():
            while not stop.is_set():
                try:
                    for key, value in sample(server.pid).items():
                        peaks[key] = max(peaks.get(key, 0), value)
                except FileNotFoundError:
                    return
                stop.wait(0.05)

        pool = ThreadPoolExecutor(max_workers=1)
        worker = None if args.timing_only else pool.submit(monitor)
        try:
            for i in range(args.repeats + 1):
                messages = [{"role": "user", "content":
                    "Explain how to make a simple 3D mesh of a cube, step by step."}]
                start = time.monotonic()
                result = server.complete(messages, max_tokens=args.tokens, ignore_eos=True,
                                         cache_prompt=False, seed=42)
                elapsed = time.monotonic() - start
                t = result["timings"]
                if t["predicted_n"] != args.tokens or not math.isfinite(t["predicted_per_second"]):
                    raise ValueError(t)
                replies.append(result["choices"][0]["message"]["content"])
                if i:
                    times.append(dict(decode_ts=t["predicted_per_second"], prompt_ms=t["prompt_ms"],
                                      seconds=elapsed, prompt_tokens=t["prompt_n"]))
                else:
                    cold_s = elapsed
            steady = sample(server.pid)
            if not worker:
                peaks["VmHWM"] = steady["VmHWM"]
        finally:
            stop.set()
            pool.shutdown()
            if worker:
                worker.result()
    gpu = client.stats.get("vectors", 0)
    total = gpu + client.stats.get("cpu_vectors", 0)
    if args.percent and (not gpu or total < args.repeats * (args.tokens - 1)
                         or client.stats.get("retries") or (args.adaptive and total == gpu)):
        raise RuntimeError(f"Insufficient GPU work or CPU retry: {client.stats}")
    if args.direct_kv and not client.stats.get("kv_calls"):
        raise RuntimeError("direct KV was not used")
    if args.direct_q4 and not client.stats.get("q4_calls"):
        raise RuntimeError("direct Q4_K was not used")
    if args.ivy and not client.stats.get("ivy_calls"):
        raise RuntimeError("Ivy Bridge kernel was not used")
    if args.attention_percent and not client.stats.get("attn_calls"):
        raise RuntimeError("No eligible attention operations")
    if "VmHWM" not in peaks:
        raise RuntimeError("No process memory samples")
    return dict(context=args.context, kv_cache=client.kv_cache, kv_payload_bytes=client.kv_payload_bytes,
                direct_q4=args.direct_q4, direct_kv=args.direct_kv, prompt_cache_mib=args.prompt_cache_mib,
                model=Path(args.model).name, percent=args.percent, adaptive=args.adaptive,
                ivy=args.ivy, attention_percent=args.attention_percent,
                threads=args.threads, tokens=args.tokens, timing_only=args.timing_only,
                samples=times, median_ts=statistics.median(t["decode_ts"] for t in times),
                cold_seconds=cold_s, peaks_kib=peaks, final_kib=steady, native=client.stats,
                first_reply=replies[0], consistent=len(set(replies)) == 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--server", default=".venv/chat/bin/llama-server")
    p.add_argument("--native")
    p.add_argument("--percent", type=int, default=0)
    p.add_argument("--timing-only", action="store_true",
                   help="Skip background polling and read Linux peak RSS after the last response")
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--direct-kv", action="store_true")
    p.add_argument("--direct-q4", action="store_true")
    p.add_argument("--kv-cache", choices=KV_FORMATS)
    p.add_argument("--kv-budget-mib", type=int)
    p.add_argument("--prompt-cache-mib", type=int)
    p.add_argument("--ivy", action="store_true")
    p.add_argument("--attention-percent", type=int, default=0)
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--port", type=int, default=1234)
    args = p.parse_args()
    if args.tokens < 2 or args.repeats < 1:
        p.error("require at least two tokens and one measured run")
    print(json.dumps(measure(args), indent=2))
