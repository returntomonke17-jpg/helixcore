import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np


def _worker(timeout, **args):
    env = os.environ.copy()
    if args.get("target") == "cpu":
        env["OPENCV_OPENCL_RUNTIME"] = "disabled"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "helixcore._worker", json.dumps(args)],
            capture_output=True, timeout=timeout, env=env, text=True, errors="replace"
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"worker exceeded {timeout}s") from exc
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip()[-1000:] or f"worker exit {proc.returncode}")
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise RuntimeError("invalid worker response") from exc


def doctor():
    from .tensor import Device
    dev = Device()
    return dict(system=platform.platform(), machine=platform.machine(),
                logical_cpus=os.cpu_count(), backend=dev.backend, device=dev.name,
                fallback=dev.fallback, max_buffer_bytes=getattr(dev, "max_alloc", None),
                max_texture_dimension=dev.gl.limit if dev.backend == "opengl" else None)


def _matches(reference, candidate):
    a, b = (np.load(path, mmap_mode="r") for path in (reference, candidate))
    if a.shape != b.shape:
        return False
    return all(np.allclose(a.flat[i:i+65536], b.flat[i:i+65536], rtol=1e-3, atol=1e-4)
               for i in range(0, a.size, 65536))


def run(model, data, output, *, backend="auto", threads=None, repeats=5, timeout=300):
    """Benchmark trusted ONNX on one input and atomically save the fastest valid result."""
    model, data, output = map(Path, (model, data, output))
    if output.suffix != ".npy" or output.resolve() in (model.resolve(), data.resolve()):
        raise ValueError("choose a separate .npy output path")
    if backend not in ("auto", "cpu") or repeats < 1 or timeout <= 0:
        raise ValueError("invalid backend, repeats or timeout")
    if threads is not None and threads < 1:
        raise ValueError("threads must be positive")
    n = os.cpu_count() or 1
    counts = [threads] if threads else sorted({1, max(1, n // 2), n})
    configs = [("cpu", t) for t in counts]
    if backend == "auto":
        configs.append(("opencl", counts[-1]))

    trials = []
    best = reference = None
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        for index, (target, count) in enumerate(configs):
            path = Path(tmp) / f"{index}.npy"
            trial = dict(target=target, threads=count)
            trials.append(trial)
            try:
                trial.update(_worker(timeout, model=str(model), data=str(data), path=str(path),
                                     target=target, threads=count, repeats=repeats))
                if reference is None:
                    if target != "cpu":
                        raise RuntimeError("no CPU reference")
                    reference = path
                elif not _matches(reference, path):
                    raise RuntimeError("output differs from CPU reference")
            except RuntimeError as exc:
                trial["error"] = str(exc)
                path.unlink(missing_ok=True)
                continue
            if best is None or trial["median_ms"] < best["median_ms"]:
                if best is not None and winner != reference:
                    winner.unlink()
                best, winner = trial, path
            elif path != reference:
                path.unlink()
        if best is None:
            raise RuntimeError(f"No valid inference result. {trials}")
        os.replace(winner, output)
    return dict(selected=best, trials=trials, output=str(output))
