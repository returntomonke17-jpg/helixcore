import sys
import unittest
from unittest.mock import Mock

import numpy as np

import helixcore as hc
from helixcore.chat import view_probe
from helixcore.dit import TinyDiT


class Integrations(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(23)
        self.arrays = self.rng.standard_normal((3, 2, 3, 64, 64), dtype="f")
        self.plan = hc.AttentionPlan(hc.Device("cpu"), *self.arrays[:, 0, 0],
                                     gpu_rows=0, workers=2)

    def test_heads(self):
        y = self.plan.batched(*self.arrays)
        for i, j in np.ndindex(2, 3):
            np.testing.assert_allclose(y[i, j], hc.attention(*self.arrays[:, i, j]), atol=1e-5)
        with self.assertRaises(ValueError):
            self.plan.batched(self.arrays[0, :1], *self.arrays[1:])

    def test_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch dependency")
        tensors = [torch.from_numpy(x) for x in self.arrays]
        actual = self.plan.torch_sdpa(*tensors)
        expected = torch.nn.functional.scaled_dot_product_attention(*tensors)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        with self.assertRaises(ValueError):
            self.plan.torch_sdpa(tensors[0].requires_grad_(), *tensors[1:])

    def test_mlp(self):
        x, up, down = [self.rng.standard_normal(s, dtype="f") for s in
                       [(315, 64), (64, 512), (512, 16)]]
        z = x @ up
        reference = (z * (0.5*(1+np.tanh(0.79788456*z*(1+0.044715*z*z))))) @ down
        np.testing.assert_allclose(self.plan.feed_forward(x, up, down), reference,
                                   atol=2e-4, rtol=1e-4)

    def test_dit(self):
        model = TinyDiT(16)
        latent = self.rng.standard_normal((16, 16, 4), dtype="f")
        y = model(latent, 1, self.plan)
        self.assertEqual(y.shape, latent.shape)
        self.assertTrue(np.isfinite(y).all())
        self.assertFalse(np.allclose(y, model(latent, 100, self.plan)))

    def test_loopback(self):
        server = hc.ChatServer(__file__, server=sys.executable)
        self.assertEqual(server.url, "http://127.0.0.1:1234")
        self.assertIn("127.0.0.1", server.args)
        with self.assertRaises(ValueError):
            server.complete([], stream=True)

    def test_probe(self):
        client = Mock()
        function = {"name": "set_view_mode", "arguments": '{"camera_view":"top"}'}
        msg = {"tool_calls": [{"function": function}]}
        client.complete.return_value = {"choices": [{"message": msg}]}
        self.assertTrue(view_probe(client))
        function["arguments"] = '{"camera_view":"back"}'
        self.assertFalse(view_probe(client))
