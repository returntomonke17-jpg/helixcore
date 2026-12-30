import numpy as np


def attention(q, k, v, *, tile=128, out=None):
    """Single-head, unmasked scaled dot product attention on float32 matrices.

    Inputs and output may be memory mapped. Tile both axes and merge softmax
    statistics online so even a single full attention row needn't fit in RAM.
    """
    if not isinstance(tile, int) or tile < 1:
        raise ValueError("tile must be a positive integer")
    if any(x.ndim != 2 or not x.size or x.dtype != np.float32 for x in (q, k, v)):
        raise ValueError("expected nonempty 2D float32 arrays")
    if q.shape[1] != k.shape[1] or len(k) != len(v):
        raise ValueError("incompatible query, key or value shape")
    shape = (len(q), v.shape[1])
    if out is None:
        out = np.empty(shape, np.float32)
    if out.shape != shape or out.dtype != np.float32 or any(
        np.may_share_memory(out, x) for x in (q, k, v)
    ):
        raise ValueError("out must be a separate float32 array of the result shape")

    scale = np.float32(q.shape[1] ** -0.5)
    for i in range(0, len(q), tile):
        rows = q[i:i+tile]
        total = np.zeros((len(rows), v.shape[1]), np.float32)
        denom = np.zeros((len(rows), 1), np.float32)
        peak = np.full_like(denom, -np.inf)
        for j in range(0, len(k), tile):
            scores = rows @ k[j:j+tile].T
            scores *= scale
            new_peak = np.maximum(peak, scores.max(axis=1, keepdims=True))
            # Rebase both running sums when a later tile has a larger logit.
            correction = np.exp(peak - new_peak)
            scores -= new_peak
            np.exp(scores, out=scores)
            total *= correction
            total += scores @ v[j:j+tile]
            denom *= correction
            denom += scores.sum(axis=1, keepdims=True)
            peak = new_peak
        np.divide(total, denom, out=out[i:i+tile])
    return out


def split_attention(q, k, v, device, *, gpu_rows):
    """Process disjoint query rows concurrently, returning one host array."""
    from concurrent.futures import ThreadPoolExecutor

    if device.backend not in ("opengl", "opencl"):
        raise ValueError("split attention requires a GPU")
    if not isinstance(gpu_rows, int) or not 0 <= gpu_rows <= len(q):
        raise ValueError("gpu_rows must be between zero and the query count")
    if any(x.ndim != 2 or not x.size or x.dtype != np.float32 for x in (q, k, v)):
        raise ValueError("expected nonempty 2D float32 arrays")
    if q.shape[1] != k.shape[1] or len(k) != len(v):
        raise ValueError("incompatible query, key or value shape")
    if not gpu_rows:
        return attention(q, k, v)

    def gpu():
        return device.tensor(q[:gpu_rows]).attend(device.tensor(k), device.tensor(v)).numpy()

    if gpu_rows == len(q):
        return gpu()
    out = np.empty((len(q), v.shape[1]), np.float32)
    # The caller owns the GL context. Only the CPU portion moves to a worker.
    with ThreadPoolExecutor(max_workers=1) as pool:
        cpu = pool.submit(attention, q[gpu_rows:], k, v, out=out[gpu_rows:])
        out[:gpu_rows] = gpu()
        cpu.result()
    return out
