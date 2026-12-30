import argparse
import json

from .bench import benchmark, split_benchmark, tune_benchmark
from .runtime import doctor, run
from .chat import KV_FORMATS, ChatServer, chat_benchmark
from .dit import dit_benchmark


def main():
    parser = argparse.ArgumentParser(prog="helixcore")
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("doctor")
    bench = subs.add_parser("bench")
    bench.add_argument("--size", type=int, default=256)
    bench.add_argument("--repeats", type=int, default=5)
    split = subs.add_parser("split-bench")
    split.add_argument("--size", type=int, default=512)
    split.add_argument("--repeats", type=int, default=5)
    tune = subs.add_parser("tune-bench")
    tune.add_argument("--size", type=int, default=1024)
    tune.add_argument("--repeats", type=int, default=5)
    dit = subs.add_parser("dit-bench", help="Time a seeded diffusion transformer forward pass")
    dit.add_argument("--side", type=int, default=64)
    dit.add_argument("--repeats", type=int, default=5)
    dit.add_argument("--backend", choices=["cpu", "opengl"], default="opengl")
    for name in ("serve", "chat-bench"):
        chat = subs.add_parser(name)
        chat.add_argument("model", help="Local GGUF file")
        chat.add_argument("--server", default="llama-server", help="Path to the llama.cpp server")
        chat.add_argument("--port", type=int, default=1234)
        chat.add_argument("--native", help="Trusted HelixCore ggml shared library")
        chat.add_argument("--gpu-percent", type=int, default=12)
        chat.add_argument("--decode-percent", type=int, default=0,
                          help="GPU percentage for static Q6_K or Q8_0 vocabulary projection (0 disables)")
        chat.add_argument("--cpu-lead", type=int, default=0,
                          help="Complete 0..75 percent of Ivy CPU rows before GPU submission")
        chat.add_argument("--ivy", action="store_true",
                          help="Use Ivy Bridge vocabulary kernels, including CPU-only with --decode-percent 0")
        chat.add_argument("--attention-percent", type=int, default=0,
                          help="GPU share of eligible masked prompt attention queries (0..50)")
        chat.add_argument("--adaptive", action="store_true",
                          help="Time CPU and hybrid projections up to --decode-percent")
        chat.add_argument("--min-batch", type=int, default=128)
        chat.add_argument("--direct-kv", action="store_true",
                          help="Use Ivy Bridge grouped attention for single-token Q8_0 KV decode")
        chat.add_argument("--q4-rows", type=int, default=0,
                          help="Offload 0..2048 rows per large immutable direct Q4_K matrix")
        chat.add_argument("--direct-q4", action="store_true", help="Experimental packed Q4_K CPU matvec")
        cache = chat.add_mutually_exclusive_group()
        cache.add_argument("--kv-budget-mib", type=int, help="Estimate a Qwen2 KV preset for this payload budget")
        cache.add_argument("--kv-cache", choices=KV_FORMATS,
                          help="Key/value storage. Mixed uses Q8_0 keys and Q4_0 values.")
        chat.add_argument("--prompt-cache-mib", type=int, help="Budget for saved prompts. Zero disables it.")
        chat.add_argument("--context", type=int, default=4096)
        if name == "serve":
            chat.add_argument("--threads", type=int, default=2)
            modes = chat.add_mutually_exclusive_group()
            modes.add_argument("--embeddings", action="store_true", help="Mean-pooled embedding server")
            modes.add_argument("--mmproj", help="Matching local vision projector GGUF")
        else:
            chat.add_argument("--repeats", type=int, default=3)
            chat.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    infer = subs.add_parser("run")
    infer.add_argument("model")
    infer.add_argument("data")
    infer.add_argument("output")
    infer.add_argument("--backend", choices=["auto", "cpu"], default="auto")
    infer.add_argument("--threads", type=int)
    infer.add_argument("--repeats", type=int, default=5)
    infer.add_argument("--timeout", type=int, default=300)
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        if command == "serve":
            return ChatServer(**args).serve()
        commands = {"doctor": doctor, "bench": benchmark, "split-bench": split_benchmark,
                    "tune-bench": tune_benchmark, "run": run,
                    "dit-bench": dit_benchmark, "chat-bench": chat_benchmark}
        print(json.dumps(commands[command](**args), indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
