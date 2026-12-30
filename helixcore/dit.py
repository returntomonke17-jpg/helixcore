"""A small seeded diffusion transformer for end-to-end kernel measurements."""
from statistics import median
from time import perf_counter

import numpy as np

from .plan import AttentionPlan
from .tensor import Device


def _norm(x):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x*x).mean(-1, keepdims=True) + np.float32(1e-6))


def _embed(t, width):
    freq = np.exp(np.arange(width//2, dtype="f") * (-np.log(10000.)*2/width)).astype("f")
    phase = np.asarray(t, dtype="f").reshape(-1, 1) * freq
    return np.concatenate([np.cos(phase), np.sin(phase)], axis=1)


class TinyDiT:
    """Two blocks, two heads, 2x2 patches and adaptive layer normalization."""

    def __init__(self, side):
        self.side = side
        self.tokens = side*side//4
        rng = np.random.default_rng(123)
        def weight(m, n):
            return rng.standard_normal((m, n), dtype="f") * np.float32(m**-0.5)
        y, x = np.indices((side//2, side//2))
        self.pos = np.hstack([_embed(y, 64), _embed(x, 64)])
        self.patch = weight(16, 128)
        self.time = weight(128, 128)
        self.blocks = [(weight(128, 768), weight(128, 384), weight(128, 128),
                        weight(128, 512), weight(512, 128)) for _ in range(2)]
        self.final = weight(128, 256)
        self.output = weight(128, 16)

    def __call__(self, latent, timestep, plan):
        h = self.side//2
        patches = latent.reshape(h, 2, h, 2, 4).transpose(0, 2, 1, 3, 4)
        x = patches.reshape(-1, 16) @ self.patch + self.pos
        t = _embed(timestep, 128) @ self.time
        t = t / (1 + np.exp(-t))
        for mod, qkv, proj, up, down in self.blocks:
            shift, scale, gate, bias, gain, mix = np.split(t @ mod, 6, axis=1)
            a = (_norm(x)*(1+scale)+shift) @ qkv
            q, k, v = a.reshape(-1, 3, 2, 64).transpose(1, 2, 0, 3)
            heads = plan.batched(q, k, v)
            x += gate * (heads.transpose(1, 0, 2).reshape(-1, 128) @ proj)
            x += mix * plan.feed_forward(_norm(x)*(1+gain)+bias, up, down)
        shift, scale = np.split(t @ self.final, 2, axis=1)
        y = (_norm(x)*(1+scale)+shift) @ self.output
        return y.reshape(h, h, 2, 2, 4).transpose(0, 2, 1, 3, 4).reshape(latent.shape)


def dit_benchmark(side=64, repeats=5, backend="opengl"):
    if side not in (16, 32, 64, 96, 128) or repeats < 1:
        raise ValueError("expected side 16, 32, 64, 96 or 128 and positive repeats")
    model = TinyDiT(side)
    dev = Device(backend)
    rng = np.random.default_rng(72)
    arrays = rng.standard_normal((3, model.tokens, 64), dtype="f")
    plans = {"cpu": AttentionPlan(dev, *arrays, gpu_rows=0, workers=2)}
    if dev.backend == "opengl":
        for frac in (1, 2, 4):
            rows = model.tokens*frac//4
            plans[f"gl_rows_{rows}"] = AttentionPlan(dev, *arrays, gpu_rows=rows, workers=2)
    samples = {key: [] for key in plans}
    error = 0.
    for i in range(repeats+1):
        latent = rng.standard_normal((side, side, 4), dtype="f")
        outputs = {}
        for key in rng.permutation(list(plans)):
            start = perf_counter()
            outputs[key] = model(latent, 999-i, plans[key])
            delay = 1000*(perf_counter()-start)
            if i:
                samples[key].append(delay)
        for y in outputs.values():
            if not np.isfinite(y).all():
                raise ValueError("nonfinite output")
            np.testing.assert_allclose(y, outputs["cpu"], rtol=1e-3, atol=1e-4)
            error = max(error, float(np.max(np.abs(y-outputs["cpu"]))))
    times = {key: median(ts) for key, ts in samples.items()}
    return dict(device=dev.name, latent_side=side, tokens=model.tokens, repeats=repeats,
                weights="synthetic", median_ms=times, fastest=min(times, key=times.get),
                max_abs_error=error)
