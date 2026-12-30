import unittest
from unittest.mock import patch

import numpy as np
import helixcore as hc


def softmax(a):
    y = np.exp(a - a.max(axis=1, keepdims=True))
    return y / y.sum(axis=1, keepdims=True)


class CPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = hc.Device("cpu")

    def setUp(self):
        self.rng = np.random.default_rng(123)

    def matrix(self, m, n):
        return self.rng.standard_normal((m, n)).astype("f")

    def check(self, actual, expected):
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-4, atol=1e-5)

    def test_ops(self):
        a, w, b = self.matrix(17, 27), self.matrix(27, 83), self.matrix(1, 83)
        x, y, bias = map(self.d.tensor, (a, w, b))
        result = a @ w + b
        self.check(x.linear(y, bias, relu=True), np.maximum(result, 0))
        self.check(((x @ y) + bias).relu() * bias, np.maximum(result, 0)*b)
        self.check(x + x, a+a)
        self.check(x.rms_norm(), a/np.sqrt((a*a).mean(1, keepdims=True)+1e-5))
        self.check(self.d.tensor(result*50).softmax(), softmax(result*50))

    def test_attention(self):
        for rows, keys, depth, channels in [(1, 1, 1, 1), (7, 64, 12, 5), (131, 145, 9, 69)]:
            a, b, v = self.matrix(rows, depth), self.matrix(keys, depth), self.matrix(keys, channels)
            x, k, value = map(self.d.tensor, (a, b, v))
            self.check(x.attend(k, value), softmax(a @ b.T / np.sqrt(depth)) @ v)

    def test_packed(self):
        w = self.matrix(135, 139)
        w[:, 0] = 0
        x = self.matrix(3, 135)
        q, scales = hc.Linear8.pack(w)
        self.assertTrue(np.all(np.abs(q*scales-w) <= scales*0.501))
        layer = hc.Linear8(self.d, q, scales)
        self.check(layer(self.d.tensor(x)), (x @ q.astype("f")) * scales)

    def test_custom(self):
        square = self.d.compile("""
        __kernel void square(__global const float *a, __global float *out) {
            int i = get_global_id(0); out[i] = a[i]*a[i];
        }""", "square", np.square)
        a = self.matrix(7, 9)
        self.check(square(self.d.tensor(a)), a*a)

    def test_validation(self):
        a = self.d.tensor([[1, 2]])
        with self.assertRaises(ValueError):
            a @ a
        with self.assertRaises(ValueError):
            a + hc.Device("cpu").tensor([[1, 2]])
        with self.assertRaises(ValueError):
            a.rms_norm(0)


class GPU(CPU):
    @classmethod
    def setUpClass(cls):
        try:
            cls.d = hc.Device("opencl")
        except RuntimeError as exc:
            import os
            if os.getenv("HELIX_REQUIRE_GPU"):
                raise
            raise unittest.SkipTest(str(exc))


class OpenGL(CPU):
    @classmethod
    def setUpClass(cls):
        try:
            cls.d = hc.Device("opengl")
        except RuntimeError as exc:
            import os
            if os.getenv("HELIX_REQUIRE_GL"):
                raise
            raise unittest.SkipTest(str(exc))


    def test_shader(self):
        op = self.d.compile("", "blend", None, glsl="readAt(a,x,y)*2.0 + readAt(b,x,y)")
        a, b = self.matrix(7, 23), self.matrix(7, 23)
        self.check(op(self.d.tensor(a), self.d.tensor(b)), 2*a+b)

    def test_split(self):
        q, k, v = self.matrix(133, 7), self.matrix(99, 7), self.matrix(99, 11)
        expected = hc.attention(q, k, v)
        for rows in (0, 1, 129, 133):
            np.testing.assert_allclose(hc.split_attention(q, k, v, self.d, gpu_rows=rows),
                                       expected, rtol=1e-4, atol=1e-5)
        with self.assertRaises(ValueError):
            hc.split_attention(q, k, v, self.d, gpu_rows=-1)

    def test_auto_without_opencl(self):
        with patch.object(hc.Device, "_open", side_effect=RuntimeError("missing driver")):
            d = hc.Device()
            self.assertEqual(d.backend, "opengl")
            self.assertIn("missing driver", d.fallback)
            self.check(self.d.tensor([[2]]).relu(), [[2]])
            self.check(d.tensor([[3]]).relu(), [[3]])


class Fallback(unittest.TestCase):
    def test_driver_failure(self):
        with patch.object(hc.Device, "_open", side_effect=RuntimeError("missing driver")):
            with patch("helixcore.gl.Graphics", side_effect=RuntimeError("missing GL")):
                d = hc.Device()
            self.assertIn("missing driver", d.fallback)
            self.assertEqual(d.backend, "cpu")
            with self.assertRaises(RuntimeError):
                hc.Device("opencl")
