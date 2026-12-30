from pathlib import Path
import tempfile
import unittest

import numpy as np
import helixcore as hc

try:
    import cv2
    import onnx
    from onnx import helper as h
except ImportError:
    onnx = None


@unittest.skipIf(onnx is None, "install dev extra")
class TestRunner(unittest.TestCase):
    def test_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            model, data, output = [Path(folder)/p for p in ("net.onnx", "x.npy", "y.npy")]
            x, y = [h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 3])
                    for name in ("x", "y")]
            graph = h.make_graph([h.make_node("Relu", ["x"], ["y"])], "test", [x], [y])
            onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 13)]), model)
            np.save(data, np.array([[-1, 0, 2]], "f"))
            report = hc.run(model, data, output, threads=1, repeats=1)
            np.testing.assert_equal(np.load(output), [[0, 0, 2]])
            self.assertEqual(len(report["trials"]), 2)
