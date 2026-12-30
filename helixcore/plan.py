"""Reusable host-to-host scaled dot product attention."""
from copy import copy
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter

import numpy as np

from .attention import attention


def _cpu(q, k, v, out):
    # Bound the working score matrix to 512 KiB, including for large key sets.
    if len(k) > 4096:
        return attention(q, k, v, out=out)
    step = min(256, 131072 // len(k))
    scale = np.float32(q.shape[1] ** -0.5)
    for i in range(0, len(q), step):
        rows = slice(i, i+step)
        s = q[rows] @ k.T
        s *= scale
        s -= s.max(axis=1, keepdims=True)
        np.exp(s, out=s)
        s *= np.reciprocal(s.sum(axis=1, keepdims=True))
        np.matmul(s, v, out=out[rows])


class AttentionPlan:
    """Reuse a device and fixed shapes across calls with changing data."""

    def __init__(self, device, q, k, v, *, gpu_rows, workers=1):
        self.device = device
        self.shapes = (q.shape, k.shape, v.shape)
        self._validate(q, k, v)
        if not isinstance(gpu_rows, int) or not 0 <= gpu_rows <= len(q):
            raise ValueError("invalid GPU row count")
        if workers not in (1, 2):
            raise ValueError("workers must be 1 or 2")
        self.workers = workers
        self.rows = gpu_rows
        self.trials = []
        self.pool = None
        self.pipeline = None
        if gpu_rows:
            if device.backend != "opengl":
                raise ValueError("GPU plans require OpenGL")
            if (q.shape[1] == v.shape[1] == 64 and len(k) % 64 == 0 and gpu_rows % 4 == 0
                    and max(gpu_rows, len(k)) <= device.gl.limit):
                from .packed_gl import PackedAttention
                self.pipeline = PackedAttention(device.gl, gpu_rows, len(k))

    def _validate(self, q, k, v):
        if any(x.ndim != 2 or not x.size or x.dtype != np.float32 or x.shape != shape
               for x, shape in zip((q, k, v), self.shapes)):
            raise ValueError("expected matching nonempty float32 matrices")
        if q.shape[1] != k.shape[1] or len(k) != len(v):
            raise ValueError("incompatible attention shapes")

    def _parallel_rows(self, fn, count):
        if self.workers == 1 or count < 2:
            return fn(slice(None))
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1)
        mid = count // 2
        job = self.pool.submit(fn, slice(0, mid))
        try:
            fn(slice(mid, None))
        finally:
            job.result()

    def __call__(self, q, k, v):
        self._validate(q, k, v)
        out = np.empty((len(q), v.shape[1]), np.float32)
        self._execute(q, k, v, out)
        return out

    def _execute(self, q, k, v, out):
        n = self.rows
        if self.pipeline:
            self.pipeline.submit(q[:n], k, v)
        elif n:
            tensor = self.device.tensor
            pending = tensor(q[:n]).attend(tensor(k), tensor(v))
        if n < len(q):
            def host(rows):
                _cpu(q[n:][rows], k, v, out[n:][rows])
            self._parallel_rows(host, len(q)-n)
        if self.pipeline:
            self.pipeline.read(out[:n])
        elif n:
            out[:n] = pending.numpy()

    def feed_forward(self, x, up, down):
        """CPU two-layer FP32 MLP with tanh-approximate GELU and no bias."""
        if any(a.dtype != np.float32 or a.ndim != 2 or not a.size for a in (x, up, down)):
            raise ValueError("expected nonempty FP32 matrices")
        if x.shape[1] != up.shape[0] or up.shape[1] != down.shape[0]:
            raise ValueError("incompatible feed-forward dimensions")
        out = np.empty((len(x), down.shape[1]), np.float32)
        tile = max(1, 65536 // up.shape[1])

        def compute(rows):
            src, dest = x[rows], out[rows]
            for start in range(0, len(src), tile):
                chunk = slice(start, start+tile)
                z = src[chunk] @ up
                tmp = z*z
                tmp *= 0.044715
                tmp += 1
                tmp *= z
                tmp *= 0.79788456
                np.tanh(tmp, out=tmp)
                tmp += 1
                tmp *= 0.5
                z *= tmp
                np.matmul(z, down, out=dest[chunk])
        self._parallel_rows(compute, len(x))
        return out

    def batched(self, q, k, v):
        """Apply a calibrated plan to [..., tokens, width] NumPy arrays."""
        batch = q.shape[:-2]
        if not batch or any(x.shape[:-2] != batch or x.shape[-2:] != shape
                            or x.dtype != np.float32 for x, shape in zip((q, k, v), self.shapes)):
            raise ValueError("expected matching float32 batch/head axes and calibrated matrices")
        out = np.empty(batch + (q.shape[-2], v.shape[-1]), np.float32)
        for idx in np.ndindex(batch):
            self._execute(q[idx], k[idx], v[idx], out[idx])
        return out

    def torch_sdpa(self, q, k, v):
        """Unmasked, noncausal FP32 inference for [batch, heads, tokens, width]."""
        import torch
        if any(x.ndim != 4 or x.device.type != "cpu" or x.requires_grad or x.dtype != torch.float32
               for x in (q, k, v)):
            raise ValueError("expected 4D CPU float32 tensors without gradients")
        return torch.from_numpy(self.batched(q.numpy(), k.numpy(), v.numpy()))

    @classmethod
    def tune(cls, device, q, k, v, *, repeats=5):
        """Time changing execution strategies once, outside the inference loop."""
        if not isinstance(repeats, int) or repeats < 1:
            raise ValueError("repeats must be positive")
        cpu = cls(device, q, k, v, gpu_rows=0)
        reference = attention(q, k, v)
        if not np.isfinite(reference).all():
            raise ValueError("nonfinite reference output")
        rows = [0]
        if device.backend == "opengl" and max(*q.shape, *k.shape, *v.shape) <= device.gl.limit:
            rows = sorted({len(q)*i//8 for i in (0, 1, 2, 3, 4, 5, 8)})
        # Keep one set of GL resources per split, shared between CPU variants.
        # The packed implementation bounds scratch memory by tiling query rows.
        plans = []
        trials = []
        for n in rows:
            try:
                plan = cls(device, q, k, v, gpu_rows=n) if n else cpu
                plans.append(plan)
                if len(q)-n >= 2:
                    dual = copy(plan)
                    dual.workers = 2
                    plans.append(dual)
            except Exception as exc:
                if not n:
                    raise
                trials.append(dict(gpu_rows=n, error=str(exc)))

        samples = {p: [] for p in plans}
        errors = {p: 0.0 for p in plans}
        rng = np.random.default_rng(41)
        for step in range(repeats+1):
            # Rotate order to distribute clock changes across candidates.
            for index in rng.permutation(len(plans)):
                p = plans[index]
                if p not in samples:
                    continue
                try:
                    start = perf_counter()
                    y = p(q, k, v)
                    elapsed = (perf_counter()-start)*1000
                    np.testing.assert_allclose(y, reference, atol=1e-4, rtol=1e-3)
                    errors[p] = max(errors[p], float(np.max(np.abs(y-reference))))
                    if step:
                        samples[p].append(elapsed)
                except Exception as exc:
                    if not p.rows and p.workers == 1:
                        raise
                    trials.append(dict(gpu_rows=p.rows, workers=p.workers, error=str(exc)))
                    del samples[p]
        winner = min(samples, key=lambda p: median(samples[p]))
        for p in plans:
            if p is not winner and p.pool:
                p.pool.shutdown()
            if p in samples:
                trials.append(dict(gpu_rows=p.rows, workers=p.workers,
                                   median_ms=median(samples[p]), max_abs_error=errors[p]))
        # Drop losing textures while the context is current. ModernGL defers
        # deletion until gc(), which can otherwise retain the full tuning set.
        if device.backend == "opengl":
            plans.clear()
            samples.clear()
            errors.clear()
            p = plan = dual = None
            with device.gl.ctx:
                device.gl.ctx.gc()
        winner.trials = trials
        return winner
