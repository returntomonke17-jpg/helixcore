import os
import unittest
from unittest.mock import patch

import numpy as np

import helixcore as hc


def inputs(rows, keys, width=64):
    return [np.random.default_rng(i).standard_normal((n, width), dtype=np.float32)
            for i, n in enumerate((rows, keys, keys))]


def check(test, plan, arrays):
    q, k, v = arrays
    y = plan(q, k, v)
    s = q.astype("d") @ k.T / np.sqrt(q.shape[1])
    p = np.exp(s - s.max(1, keepdims=True))
    expected = (p / p.sum(1, keepdims=True)) @ v
    test.assertEqual(y.dtype, np.float32)
    np.testing.assert_allclose(y, expected, atol=1e-5, rtol=1e-4)


class Host(unittest.TestCase):
    def test_cpu(self):
        d = hc.Device("cpu")
        for args in [(147, 65, 5), (4, 4097, 5), (5, 4, 1)]:
            arrays = inputs(*args)
            for workers in (1, 2):
                plan = hc.AttentionPlan(d, *arrays, workers=workers, gpu_rows=0)
                check(self, plan, arrays)
        check(self, hc.AttentionPlan.tune(d, *arrays, repeats=1), arrays)

    def test_bad_input(self):
        d = hc.Device("cpu")
        q, k, v = inputs(16, 64)
        for rows in (-1, 1, 17):
            with self.assertRaises(ValueError):
                hc.AttentionPlan(d, q, k, v, gpu_rows=rows)
        plan = hc.AttentionPlan(d, q, k, v, gpu_rows=0)
        with self.assertRaises(ValueError):
            plan(q[1:], k, v)
        with self.assertRaises(ValueError):
            plan(q, k, v.astype("d"))


class Mixed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.d = hc.Device("opengl")
        except RuntimeError as exc:
            if os.getenv("HELIX_REQUIRE_GL"):
                raise
            raise unittest.SkipTest(str(exc))

    def test_reuse(self):
        for rows in (4, 64, 128):
            arrays = inputs(128, 192)
            plan = hc.AttentionPlan(self.d, *arrays, gpu_rows=rows, workers=2)
            self.assertIsNotNone(plan.pipeline)
            check(self, plan, arrays)
            check(self, plan, [x[::-1]*2 for x in arrays])
            check(self, plan, [x[:, ::-1] for x in arrays])

    def test_partial_tile(self):
        arrays = inputs(76, 128)
        plan = hc.AttentionPlan(self.d, *arrays, gpu_rows=76)
        plan.pipeline.tile = 32
        check(self, plan, arrays)
        check(self, plan, [x[::-1] for x in arrays])

    def test_nonpacked(self):
        arrays = inputs(57, 101, 7)
        plan = hc.AttentionPlan(self.d, *arrays, gpu_rows=9, workers=2)
        self.assertIsNone(plan.pipeline)
        check(self, plan, arrays)

    def test_tune(self):
        arrays = inputs(64, 128)
        plan = hc.AttentionPlan.tune(self.d, *arrays, repeats=2)
        self.assertTrue(all("median_ms" in t for t in plan.trials))
        best = min(plan.trials, key=lambda t: t["median_ms"])
        self.assertEqual((plan.rows, plan.workers), (best["gpu_rows"], best["workers"]))
        check(self, plan, [x[::-1] for x in arrays])

    def test_bad_shader_rejected(self):
        arrays = inputs(64, 64)
        with patch("helixcore.packed_gl.PackedAttention.read",
                   lambda self, out: out.fill(np.nan)):
            plan = hc.AttentionPlan.tune(self.d, *arrays, repeats=1)
        self.assertEqual(plan.rows, 0)
        self.assertTrue(any("error" in t for t in plan.trials))
