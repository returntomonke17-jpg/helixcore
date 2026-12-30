"""Compare a small transformer-style block on available devices."""
import statistics
import time

import numpy as np

from .tensor import Device


def benchmark(size=256, repeats=5):
    if not 1 <= size <= 4096 or repeats < 1:
        raise ValueError("use 1..4096 tokens and positive repeats")
    rng = np.random.default_rng(43)
    arrays = [rng.normal(0, 0.125, shape).astype("f") for shape in
              [(size, 64), (64, 64), (64, 64), (64, 64), (64, 64)]]
    report = {"tokens": size, "width": 64, "repeats": repeats}
    for target in ("cpu", "opencl", "opengl"):
        try:
            dev = Device(target)
            x, q, k, v, proj = map(dev.tensor, arrays)

            def block():
                a = x.rms_norm()
                return x + ((a @ q).attend(a @ k, a @ v) @ proj)

            y = block().numpy()
            if not np.isfinite(y).all():
                raise ValueError("nonfinite output")
            if target == "cpu":
                reference = y
            else:
                np.testing.assert_allclose(y, reference, atol=1e-4, rtol=1e-3)
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                out = block()
                dev.synchronize()
                samples.append((time.perf_counter() - start)*1000)
            report[target] = dict(device=dev.name, median_ms=statistics.median(samples),
                                  max_abs_error=float(np.max(np.abs(out.numpy()-reference))))
        except Exception as exc:
            if target == "cpu":
                raise
            report[target] = dict(error=str(exc))
    report["fastest"] = min((t for t in ("cpu", "opencl", "opengl") if "median_ms" in report[t]),
                            key=lambda t: report[t]["median_ms"])
    return report


def split_benchmark(size=512, repeats=5):
    """Include host transfers, CPU worker startup and output readback in every trial."""
    from .attention import attention, split_attention

    if not 1 <= size <= 4096 or repeats < 1:
        raise ValueError("use 1..4096 tokens and positive repeats")
    device = Device("opengl")
    rng = np.random.default_rng(43)
    q, k, v = [rng.standard_normal((size, 64)).astype("f") for _ in range(3)]
    reference = attention(q, k, v)
    trials = []
    for rows in sorted({0, size//8, size//4, size//2, size*3//4, size}):
        samples = []
        for _ in range(repeats+1):
            start = time.perf_counter()
            y = split_attention(q, k, v, device, gpu_rows=rows)
            samples.append((time.perf_counter()-start)*1000)
            np.testing.assert_allclose(y, reference, atol=1e-4, rtol=1e-3)
        trials.append(dict(gpu_rows=rows, median_ms=statistics.median(samples[1:]),
                           max_abs_error=float(np.max(np.abs(y-reference)))))
    return dict(device=device.name, tokens=size, width=64, repeats=repeats,
                trials=trials, fastest=min(trials, key=lambda t: t["median_ms"]))


def tune_benchmark(size=1024, repeats=5):
    """Compare persistent CPU, GPU and mixed plans, then validate on fresh inputs."""
    from .plan import AttentionPlan
    from .attention import attention

    if not 1 <= size <= 4096 or repeats < 1:
        raise ValueError("use 1..4096 tokens and positive repeats")
    dev = Device("opengl")
    rng = np.random.default_rng(43)
    q, k, v = rng.standard_normal((3, size, 64), dtype=np.float32)
    plan = AttentionPlan.tune(dev, q, k, v, repeats=repeats)
    valid = [t for t in plan.trials if "median_ms" in t]
    fastest = min(valid, key=lambda t: t["median_ms"])
    candidates = {"selected": plan}
    for name, rows in (("cpu", 0), ("opengl", size)):
        trials = [t for t in valid if t["gpu_rows"] == rows]
        if trials:
            best = min(trials, key=lambda t: t["median_ms"])
            if best == fastest:
                continue
            candidates[name] = AttentionPlan(dev, q, k, v, gpu_rows=rows, workers=best["workers"])

    # Measure on unseen tensors after selecting the split. Include both transfers.
    timings = {name: [] for name in candidates}
    error = 0.0
    for step in range(repeats+1):
        q, k, v = rng.standard_normal((3, size, 64), dtype=np.float32)
        reference = attention(q, k, v)
        for name in rng.permutation(list(candidates)):
            run = candidates[name]
            start = time.perf_counter()
            y = run(q, k, v)
            elapsed = (time.perf_counter()-start)*1000
            if step:
                timings[name].append(elapsed)
            np.testing.assert_allclose(y, reference, atol=1e-4, rtol=1e-3)
            error = max(error, float(np.max(np.abs(y-reference))))
    held_out = {name: statistics.median(ts) for name, ts in timings.items()}
    if plan.rows in (0, size):
        held_out["cpu" if not plan.rows else "opengl"] = held_out["selected"]
    single = min(t for name, t in held_out.items() if name != "selected")
    return dict(device=dev.name, tokens=size, width=64, repeats=repeats, trials=plan.trials,
                fastest=fastest, held_out_ms=held_out, held_out_max_abs_error=error,
                speedup_vs_single=single/held_out["selected"])
