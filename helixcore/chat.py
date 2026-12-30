"""Manage a local llama.cpp server and speak its OpenAI-compatible HTTP API."""
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


from .kv import KV_FORMATS, plan_kv


class ChatServer:
    """One GGUF, one local inference slot. Only loopback connections are accepted."""

    def __init__(self, model, *, server="llama-server", threads=2, port=1234, context=4096,
                 native=None, gpu_percent=12, min_batch=128, decode_percent=0, adaptive=False,
                 embeddings=False, mmproj=None, ivy=False, attention_percent=0, cpu_lead=0,
                 direct_q4=False, q4_rows=0, direct_kv=False, kv_cache=None, kv_budget_mib=None,
                 prompt_cache_mib=None, request_timeout=180):
        binary = shutil.which(str(server))
        if not binary or not Path(model).is_file():
            raise ValueError("provide an executable llama-server and a local GGUF model")
        if threads < 1 or context < 128 or not 1 <= port <= 65535:
            raise ValueError("invalid thread count, context or port")
        self.binary = Path(binary).resolve()
        self.model = Path(model).resolve()
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.args = [str(self.binary), "-m", str(self.model), "--host", "127.0.0.1",
                     "--port", str(port), "-a", "helixcore", "-t", str(threads),
                     "-tb", str(threads), "-c", str(context), "-np", "1", "-ngl", "0",
                     "--jinja", "--no-webui"]
        if embeddings and mmproj:
            raise ValueError("select either embeddings or a multimodal projector")
        self.embeddings = embeddings
        if embeddings:
            self.args.extend(["--embedding", "--pooling", "mean", "-b", "512", "-ub", "512"])
        if mmproj:
            projector = Path(mmproj).resolve()
            if not projector.is_file():
                raise ValueError("provide a matching local GGUF multimodal projector")
            self.args.extend(["--mmproj", str(projector)])
        self.env = os.environ.copy()
        if not 0 <= decode_percent <= 50 or (decode_percent and not native):
            raise ValueError("decode percentage must be 0..50 and requires a native plugin")
        if adaptive and not decode_percent:
            raise ValueError("adaptive scheduling requires a positive decode percentage")
        if type(q4_rows) is not int or not 0 <= q4_rows <= 2048 or (q4_rows and not direct_q4):
            raise ValueError("Q4_K GPU rows must be 0..2048 and require direct Q4_K")
        if type(cpu_lead) is not int or not 0 <= cpu_lead <= 75 or (cpu_lead and not (ivy and decode_percent)):
            raise ValueError("CPU lead must be 0..75 and requires Ivy kernels and GPU decoding")
        if ivy and not native:
            raise ValueError("Ivy Bridge kernels require a native plugin")
        if not 0 <= attention_percent <= 50 or (attention_percent and not native):
            raise ValueError("attention percentage must be 0..50 and requires a native plugin")
        if direct_q4 and not native:
            raise ValueError("direct Q4_K requires a native plugin")
        self.kv_payload_bytes = None
        if kv_budget_mib is not None:
            if kv_cache is not None:
                raise ValueError("choose either a KV format or a budget")
            kv_cache, self.kv_payload_bytes = plan_kv(self.model, context, kv_budget_mib)
        self.kv_cache = kv_cache = "f16" if kv_cache is None else kv_cache
        if direct_kv and (not native or kv_cache != "q8_0"):
            raise ValueError("direct KV attention requires a native plugin and Q8_0 keys and values")
        if kv_cache not in KV_FORMATS:
            raise ValueError("unknown KV cache format")
        if prompt_cache_mib is not None:
            if not isinstance(prompt_cache_mib, int) or prompt_cache_mib < 0:
                raise ValueError("prompt cache budget must be nonnegative")
            self.args.extend(["--cache-ram", str(prompt_cache_mib)])
        if request_timeout <= 0:
            raise ValueError("request timeout must be positive")
        self.request_timeout = request_timeout
        if attention_percent and kv_cache != "f16":
            raise ValueError("GPU prompt attention requires f16 keys and values")
        if kv_cache != "f16" and embeddings:
            raise ValueError("quantized KV cache is for generative models")
        if attention_percent or kv_cache != "f16":
            self.args.extend(["-fa", "on"])
        if kv_cache != "f16":
            key, value = KV_FORMATS[kv_cache]
            self.args.extend(["-ctk", key, "-ctv", value])
        self.native = native
        self.stats = {}
        if native is not None:
            plugin = Path(native).resolve()
            if not plugin.is_file():
                raise ValueError("missing ggml plugin, build it with native/build.sh")
            if not 1 <= gpu_percent <= 95 or not 1 <= min_batch <= 2048:
                raise ValueError("GPU percentage must be 1..95 and minimum batch 1..2048")
            self.env.update(GGML_BACKEND_PATH=str(plugin), HELIX_GPU_PERCENT=str(gpu_percent),
                            HELIX_MIN_BATCH=str(min_batch), HELIX_DECODE_PERCENT=str(decode_percent),
                            HELIX_ADAPTIVE="1" if adaptive else "0",
                            HELIX_DIRECT_KV="1" if direct_kv else "0",
                            HELIX_Q4_ROWS=str(q4_rows), HELIX_DIRECT_Q4="1" if direct_q4 else "0",
                            HELIX_CPU_LEAD=str(cpu_lead), HELIX_IVY="1" if ivy else "0", HELIX_ATTN_PERCENT=str(attention_percent))
        if sys.platform.startswith("linux"):
            libs = self.env.get("LD_LIBRARY_PATH")
            self.env["LD_LIBRARY_PATH"] = str(self.binary.parent) + (":" + libs if libs else "")
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def serve(self):
        route = "embeddings" if self.embeddings else "chat/completions"
        print(f"Local endpoint {self.url}/v1/{route}  model helixcore", flush=True)
        status = subprocess.call(self.args, env=self.env)
        if self.native and status in (-4, -6, -7, -8, -11):
            print("Native server crashed. Restarting once with CPU only.", file=sys.stderr)
            env = self.env.copy()
            env.pop("GGML_BACKEND_PATH", None)
            status = subprocess.call(self.args, env=env)
        if status:
            raise RuntimeError(f"llama-server exited with status {status}")

    @contextlib.contextmanager
    def running(self, timeout=120):
        """Start for a bounded task and always reap the child."""
        with socket.socket() as check:
            if os.name == "posix":
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind(("127.0.0.1", self.port))
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen(self.args, env=self.env, stdout=log, stderr=log)
            self.pid = proc.pid
            try:
                deadline = time.monotonic()+timeout
                while time.monotonic() < deadline and proc.poll() is None:
                    try:
                        with self.http.open(self.url + "/health", timeout=1) as reply:
                            if json.load(reply).get("status") == "ok":
                                break
                    except (OSError, ValueError):
                        pass
                    time.sleep(0.1)
                else:
                    log.seek(max(0, log.tell()-1500))
                    raise RuntimeError("llama-server startup failed " + log.read().decode(errors="replace"))
                yield self
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                if self.native:
                    log.seek(0)
                    self.stats = _native_stats(log)

    def complete(self, messages, **options):
        payload = dict(model="helixcore", messages=messages, temperature=0, max_tokens=64)
        payload.update(options)
        if payload.get("stream"):
            raise ValueError("use the HTTP endpoint directly for streaming")
        return self._post("chat/completions", payload)

    def embed(self, texts):
        if not self.embeddings:
            raise ValueError("start with embeddings=True to encode text")
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t for t in texts):
            raise ValueError("expected a nonempty list of strings")
        response = self._post("embeddings", {"model": "helixcore", "input": texts,
                                             "encoding_format": "float"})
        return [item["embedding"] for item in sorted(response["data"], key=lambda x: x["index"])]

    def _post(self, route, payload):
        request = urllib.request.Request(self.url + "/v1/" + route,
                                         json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with self.http.open(request, timeout=self.request_timeout) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read(1024).decode(errors="replace")) from exc


def _native_stats(log):
    stats = dict(matmuls=0, gpu_rows=0, cpu_rows=0, retries=0, cache_hits=0, cache_bytes=0, vectors=0,
                 cpu_vectors=0, selected_rows=0, plan_hits=0, submit_us=0, collect_us=0, gaps=0,
                 steady_gpu=0, steady_cpu=0, projection_us=0, lead_us=0, lead_calls=0,
                 hidden_pairs=0, hidden_calls=0, hidden_count=0, hidden_bytes=0, hidden_us=0,
                 hidden_wait_us=0, hidden_submit_us=0,
                 ivy_calls=0, q4_calls=0, kv_calls=0, attn_calls=0, attn_rows=0, kv_bytes=0, kv_skipped=0)
    for line in log:
        if line.startswith(b"helixcore: renderer="):
            stats["renderer"] = line.split(b"=", 1)[1].strip().decode(errors="replace")
        if line.startswith(b"helixcore: interval selected="):
            values = re.findall(rb"(\w+)=(\d+)", line)
            stats.setdefault("intervals_us", []).append({k.decode(): int(v) for k, v in values})
        if line.startswith((b"helixcore: projection medians_us", b"helixcore: readback medians_us")):
            field = "readback_us" if b"readback" in line else "projections_us"
            values = re.findall(rb"(\d+)=(\d+)", line)
            stats.setdefault(field, []).append({k.decode(): int(v) for k, v in values})
        if line.startswith(b"helixcore: matmuls="):
            for key, value in re.findall(rb"(\w+)=(\d+)", line):
                if key.decode() in stats:
                    stats[key.decode()] += int(value)
    return stats


def view_probe(server):
    """Test tool serialization and arguments. No tool is executed."""
    tool = {"type": "function", "function": {
        "name": "set_view_mode", "description": "Set the camera view of a 3D scene.",
        "parameters": {"type": "object", "properties": {
            "camera_view": {"type": "string", "enum": ["iso", "front", "back", "right", "left", "top"]}},
            "required": ["camera_view"]}}}
    try:
        response = server.complete([
            {"role": "system", "content": "Use the provided tool to change the camera view."},
            {"role": "user", "content": "Set the camera to the top view."}],
            tools=[tool], tool_choice="auto", max_tokens=96)
        calls = response["choices"][0]["message"].get("tool_calls") or []
        if len(calls) != 1:
            return False
        function = calls[0]["function"]
        args = function["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        return function["name"] == "set_view_mode" and args == {"camera_view": "top"}
    except (KeyError, ValueError, TypeError, IndexError, RuntimeError):
        return False


def chat_benchmark(model, server, port, repeats=3, threads=(1, 2, 4), **options):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    trials = []
    for count in threads:
        with ChatServer(model, server=server, port=port, threads=count, **options).running() as client:
            messages = [{"role": "user", "content": "Explain in two sentences what a 3D mesh is."}]
            rates, elapsed, prefill = [], [], []
            for i in range(repeats+1):
                start = time.perf_counter()
                result = client.complete(messages, max_tokens=48, cache_prompt=False, seed=42)
                duration = time.perf_counter()-start
                reply = result["choices"][0]["message"]["content"]
                if not reply or not reply.strip():
                    raise RuntimeError("empty chat completion")
                if i:
                    rates.append(result["timings"]["predicted_per_second"])
                    elapsed.append(duration)
                    prefill.append(result["timings"]["prompt_ms"])
            trials.append(dict(threads=count, kv_cache=client.kv_cache, decode_tokens_s=statistics.median(rates),
                               prompt_ms=statistics.median(prefill),
                               response_s=statistics.median(elapsed), reply=reply,
                               finish=result["choices"][0]["finish_reason"],
                               tool_call=view_probe(client)))
        if client.native:
            trials[-1]["native"] = client.stats
    return dict(model=Path(model).name, repeats=repeats, trials=trials,
                fastest_threads=max(trials, key=lambda t: t["decode_tokens_s"])["threads"])
