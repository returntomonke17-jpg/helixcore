"""Eager 2D tensors. One in-order queue per device, owned by the calling thread."""
from pathlib import Path

import numpy as np

from .attention import attention


def _size(shape):
    rows, cols = shape
    if min(rows, cols) <= 0 or rows * cols >= 2**31 - 128:
        raise ValueError("expected a nonempty matrix with signed 32-bit indexing")
    return rows * cols * 4


class Device:
    def __init__(self, backend="auto", index=0):
        if backend not in ("auto", "cpu", "opencl", "opengl"):
            raise ValueError("expected auto, cpu, opencl or opengl")
        self.backend, self.name = "cpu", "NumPy CPU"
        self.fallback = None
        if backend == "cpu":
            return
        errors = []
        for target in (("opencl", "opengl") if backend == "auto" else (backend,)):
            try:
                if target == "opencl":
                    self._open(index)
                else:
                    from .gl import Graphics
                    self.gl = Graphics(index)
                    self.name = self.gl.name
                self.backend = target
                self._check()
                break
            except Exception as exc:
                errors.append(f"{target}: {exc}")
                if backend != "auto":
                    raise RuntimeError(errors[-1]) from exc
                self.backend, self.name = "cpu", "NumPy CPU"
        self.fallback = "; ".join(errors) or None

    def _open(self, index):
        import pyopencl as cl

        devices = [d for p in cl.get_platforms() for d in p.get_devices()
                   if d.type & cl.device_type.GPU and d.available and d.compiler_available]
        if not 0 <= index < len(devices):
            raise RuntimeError(f"GPU {index} unavailable ({len(devices)} found)")
        gpu = devices[index]
        self.name = f"{gpu.name.strip()} / {gpu.version} / {gpu.driver_version}"
        self.cl = cl
        self.context = cl.Context([gpu])
        self.queue = cl.CommandQueue(self.context)
        self.max_alloc = gpu.max_mem_alloc_size
        source = Path(__file__).with_name("kernels.cl").read_text()
        program = cl.Program(self.context, source).build()
        self.kernels = {k.function_name: k for k in program.all_kernels()}

    def _check(self):
        a = self.tensor([[1, 2], [3, 4]])
        np.testing.assert_allclose((a @ a).numpy(), [[7, 10], [15, 22]])
        np.testing.assert_allclose(a.softmax().numpy().sum(1), 1, atol=1e-5)
        np.testing.assert_allclose(a.attend(a, a).numpy(),
                                   attention(a.numpy(), a.numpy(), a.numpy()), atol=1e-5)

    def synchronize(self):
        if self.backend == "opencl":
            self.queue.finish()
        elif self.backend == "opengl":
            self.gl.finish()

    def _buffer(self, shape, data=None):
        size = _size(shape)
        if size > self.max_alloc:
            raise MemoryError(f"{size} bytes exceeds OpenCL allocation limit {self.max_alloc}")
        flags = self.cl.mem_flags
        if data is None:
            return self.cl.Buffer(self.context, flags.READ_WRITE, size)
        return self.cl.Buffer(self.context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=data)

    def tensor(self, data):
        a = np.asarray(data, dtype=np.float32, order="C")
        if a.ndim != 2:
            raise ValueError("expected a matrix, use shape (1, columns) for a bias")
        _size(a.shape)
        if self.backend == "opengl":
            return Tensor(self, a.shape, self.gl.upload(a))
        buf = self._buffer(a.shape, a) if self.backend == "opencl" else a.copy()
        return Tensor(self, a.shape, buf)

    def _validate(self, inputs):
        if any(not isinstance(t, Tensor) or t.device is not self for t in inputs):
            raise ValueError("all tensors must belong to the same Device")

    def _launch(self, kernel, inputs, shape, grid, group=None, scalars=()):
        self._validate(inputs)
        buf = self._buffer(shape)
        kernel(self.queue, grid, group, *(t._data for t in inputs), buf, *scalars)
        return Tensor(self, shape, buf)

    def compile(self, source, name, cpu, *, glsl=None):
        """Build a custom map with same-shaped inputs, one output and one lane per element."""
        shader = self.gl.compile_map(glsl) if self.backend == "opengl" and glsl else None
        kernel = None
        if self.backend == "opencl":
            program = self.cl.Program(self.context, source).build()
            kernel = self.cl.Kernel(program, name)

        def apply(*inputs):
            self._validate(inputs)
            if not inputs or len({x.shape for x in inputs}) != 1:
                raise ValueError("expected one or more same-shaped tensors")
            shape = inputs[0].shape
            if shader is not None:
                if len(inputs) > 3:
                    raise ValueError("GLSL maps take at most three inputs")
                buf = self.gl.run(shader, shape, *(t._data for t in inputs))
                return Tensor(self, shape, buf)
            if kernel is not None:
                return self._launch(kernel, inputs, shape, (_size(shape)//4,))
            result = self.tensor(cpu(*(t.numpy() for t in inputs)))
            if result.shape != shape:
                raise ValueError("custom map must preserve shape")
            return result
        return apply


class Tensor:
    def __init__(self, device, shape, data):
        self.device, self.shape, self._data = device, shape, data

    def numpy(self):
        if self.device.backend == "cpu":
            return self._data.copy()
        if self.device.backend == "opengl":
            return self.device.gl.download(self._data)
        out = np.empty(self.shape, np.float32)
        self.device.cl.enqueue_copy(self.device.queue, out, self._data, is_blocking=True)
        return out

    def linear(self, weight, bias=None, *, relu=False):
        dev = self.device
        dev._validate([weight] if bias is None else [weight, bias])
        m, k = self.shape
        inner, n = weight.shape
        if k != inner or (bias is not None and bias.shape != (1, n)):
            raise ValueError("linear expects [m,k], [k,n] and optional [1,n]")
        _size((m, n))
        if dev.backend == "cpu":
            y = self._data @ weight._data
            if bias is not None:
                y += bias._data
            if relu:
                np.maximum(y, 0, out=y)
            return Tensor(dev, y.shape, y)
        if dev.backend == "opengl":
            buf = dev.gl.run("linear", (m, n), self._data, weight._data,
                             self._data if bias is None else bias._data,
                             mode=int(bias is not None) + 2*int(relu))
            return Tensor(dev, (m, n), buf)
        grid = ((n+7)//8*8, (m+7)//8*8)
        args = tuple(map(np.int32, (m, n, k, bias is not None, relu)))
        return dev._launch(dev.kernels["gemm"], [self, weight, bias if bias is not None else self],
                           (m, n), grid, (8, 8), args)

    def __matmul__(self, weight):
        return self.linear(weight)

    def _map(self, other, op):
        dev = self.device
        dev._validate([other])
        if other.shape not in (self.shape, (1, self.shape[1])):
            raise ValueError("expected same shape or a single matching row")
        if dev.backend == "cpu":
            y = (np.add, np.multiply, np.maximum)[op](self._data, other._data if op != 2 else 0)
            return Tensor(dev, y.shape, y)
        if dev.backend == "opengl":
            return Tensor(dev, self.shape, dev.gl.run("map", self.shape, self._data, other._data, mode=op))
        length = _size(self.shape)//4
        return dev._launch(dev.kernels["pointwise"], [self, other], self.shape, (length,),
                           scalars=(np.int32(op), np.int32(_size(other.shape)//4)))

    def __add__(self, other):
        return self._map(other, 0)

    def __mul__(self, other):
        return self._map(other, 1)

    def relu(self):
        return self._map(self, 2)

    def softmax(self):
        return self._normalize(0)

    def rms_norm(self, epsilon=1e-5):
        if not np.isfinite(epsilon) or np.float32(epsilon) <= 0:
            raise ValueError("epsilon must be positive and finite")
        return self._normalize(epsilon)

    def _normalize(self, epsilon):
        dev = self.device
        if dev.backend == "cpu":
            a = self._data
            if epsilon:
                y = a / np.sqrt(np.mean(a*a, axis=1, keepdims=True) + np.float32(epsilon))
            else:
                y = np.exp(a - a.max(axis=1, keepdims=True))
                y /= y.sum(axis=1, keepdims=True)
            return Tensor(dev, y.shape, y)
        if dev.backend == "opengl":
            name = "rms" if epsilon else "softmax"
            return Tensor(dev, self.shape, dev.gl.run(name, self.shape, self._data, epsilon=epsilon))
        m, n = self.shape
        return dev._launch(dev.kernels["normalize"], [self], self.shape, (64*m,), (64,),
                           (np.int32(n), np.float32(epsilon)))

    def attend(self, key, value):
        dev = self.device
        dev._validate([key, value])
        m, depth = self.shape
        keys, channels = value.shape
        if key.shape != (keys, depth):
            raise ValueError("expected [queries,d], [keys,d], [keys,channels]")
        shape = (m, channels)
        _size(shape)
        if dev.backend == "cpu":
            return Tensor(dev, shape, attention(self._data, key._data, value._data))
        if dev.backend == "opengl":
            return Tensor(dev, shape, dev.gl.run("attention", shape, self._data, key._data, value._data))
        return dev._launch(dev.kernels["attend"], [self, key, value], shape,
                           (64*m, (channels+63)//64), (64, 1),
                           tuple(map(np.int32, (keys, depth, channels))))


class Linear8:
    """Weight-only per-column quantization. Supply arrays or memory maps."""
    def __init__(self, device, weights, scales):
        if weights.dtype != np.int8 or weights.ndim != 2:
            raise ValueError("weights must be a 2D int8 array")
        _size(weights.shape)
        self.device = device
        self.shape = weights.shape
        if scales.shape != (weights.shape[1],) or scales.dtype != np.float32:
            raise ValueError("expected one float32 scale per column")
        if not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("scales must be positive and finite")
        self.scale = device.tensor(scales[None, :])
        if device.backend == "cpu":
            self.weights = weights
        elif device.backend == "opengl":
            self.weights = device.gl.upload(weights)
        else:
            if weights.nbytes > device.max_alloc:
                raise MemoryError("packed weights exceed GPU allocation limit")
            flags = device.cl.mem_flags
            self.weights = device.cl.Buffer(device.context, flags.READ_ONLY | flags.COPY_HOST_PTR,
                                            hostbuf=np.ascontiguousarray(weights))

    @staticmethod
    def pack(w):
        if w.ndim != 2 or w.dtype != np.float32:
            raise ValueError("expected float32 matrix")
        _size(w.shape)
        scale = np.maximum(np.abs(w.min(0)), np.abs(w.max(0))) / 127
        if not np.isfinite(scale).all():
            raise ValueError("weights must be finite")
        scale[scale == 0] = 1
        packed = np.empty(w.shape, np.int8)
        for i in range(0, len(w), 128):
            block = w[i:i+128] / scale
            np.rint(block, out=block)
            packed[i:i+128] = block.clip(-127, 127)
        return packed, scale

    def __call__(self, x):
        dev = self.device
        dev._validate([x])
        k, n = self.shape
        m, inner = x.shape
        if inner != k:
            raise ValueError("incompatible packed weight shape")
        shape = (m, n)
        _size(shape)
        if dev.backend == "opengl":
            out = dev.gl.run("int8", shape, x._data, self.weights, self.scale._data)
        elif dev.backend == "opencl":
            out = dev._buffer(shape)
            dev.kernels["packed_linear"](dev.queue, (n, m), None, x._data, self.weights,
                                         self.scale._data, out, np.int32(k), np.int32(n))
        else:
            out = np.empty(shape, np.float32)
            for j in range(0, n, 128):
                block = self.weights[:, j:j+128].astype(np.float32)
                out[:, j:j+128] = x._data @ block
            out *= self.scale._data
        return Tensor(dev, shape, out)
