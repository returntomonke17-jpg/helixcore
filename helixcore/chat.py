"""Manage a local llama.cpp server and speak its OpenAI-compatible HTTP API."""
import contextlib
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


class ChatServer:
    """One GGUF, one local inference slot. Only loopback connections are accepted."""

    def __init__(self, model, *, server="llama-server", threads=2, port=1234, context=4096):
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
        self.env = os.environ.copy()
        if sys.platform.startswith("linux"):
            libs = self.env.get("LD_LIBRARY_PATH")
            self.env["LD_LIBRARY_PATH"] = str(self.binary.parent) + (":" + libs if libs else "")
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def serve(self):
        print(f"Local endpoint {self.url}/v1/chat/completions  model helixcore", flush=True)
        if subprocess.call(self.args, env=self.env):
            raise RuntimeError("llama-server exited unsuccessfully")

    @contextlib.contextmanager
    def running(self, timeout=120):
        """Start for a bounded task and always reap the child."""
        with socket.socket() as check:
            if os.name == "posix":
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind(("127.0.0.1", self.port))
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen(self.args, env=self.env, stdout=log, stderr=log)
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

    def complete(self, messages, **options):
        payload = dict(model="helixcore", messages=messages, temperature=0, max_tokens=64)
        payload.update(options)
        if payload.get("stream"):
            raise ValueError("use the HTTP endpoint directly for streaming")
        request = urllib.request.Request(self.url + "/v1/chat/completions",
                                         json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with self.http.open(request, timeout=180) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read(1024).decode(errors="replace")) from exc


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


def chat_benchmark(model, server, port, repeats=3, threads=(1, 2, 4)):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    trials = []
    for count in threads:
        with ChatServer(model, server=server, port=port, threads=count).running() as client:
            messages = [{"role": "user", "content": "Explain in two sentences what a 3D mesh is."}]
            rates, elapsed = [], []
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
            trials.append(dict(threads=count, decode_tokens_s=statistics.median(rates),
                               response_s=statistics.median(elapsed), reply=reply,
                               finish=result["choices"][0]["finish_reason"],
                               tool_call=view_probe(client)))
    return dict(model=Path(model).name, repeats=repeats, trials=trials,
                fastest_threads=max(trials, key=lambda t: t["decode_tokens_s"])["threads"])
