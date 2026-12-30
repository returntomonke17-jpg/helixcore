"""One isolated OpenCV configuration. The parent handles driver failures."""
import json
import statistics
import sys
from time import perf_counter

import cv2 as cv
import numpy as np


def probe():
    cv.ocl.setUseOpenCL(True)
    active = bool(cv.ocl.useOpenCL())
    targets = cv.dnn.getAvailableTargets(cv.dnn.DNN_BACKEND_OPENCV)
    return {
        "opencl_runtime": cv.ocl.haveOpenCL(),
        "opencl_device": cv.ocl.Device_getDefault().name() if active else None,
        "dnn_opencl": active and cv.dnn.DNN_TARGET_OPENCL in targets,
    }


def evaluate(model, data, path, target, threads, repeats):
    cv.setNumThreads(threads)
    info = {}
    device = cv.dnn.DNN_TARGET_CPU
    if target == "opencl":
        info = probe()
        if not info["dnn_opencl"]:
            raise RuntimeError(f"OpenCL DNN unavailable ({info['opencl_device'] or 'no device'})")
        device = cv.dnn.DNN_TARGET_OPENCL
    else:
        cv.ocl.setUseOpenCL(False)

    x = np.load(data, mmap_mode="r", allow_pickle=False)
    if x.dtype != np.float32 or x.ndim < 2 or not x.size:
        raise ValueError("expected a nonempty float32 .npy tensor of rank >= 2")
    net = cv.dnn.readNetFromONNX(model)
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(device)
    names = net.getUnconnectedOutLayersNames()
    if len(names) != 1:
        raise ValueError("only single-output graphs are supported")

    times = []
    for _ in range(repeats + 1):
        start = perf_counter()
        net.setInput(x)
        y = net.forward(names[0])
        times.append(1000 * (perf_counter() - start))
    if y.dtype != np.float32 or not y.size or not np.isfinite(y).all():
        raise ValueError("expected finite float32 model output")
    np.save(path, y, allow_pickle=False)
    return dict(info, median_ms=statistics.median(times[1:]), warmup_ms=times[0],
                shape=list(y.shape))


if __name__ == "__main__":
    try:
        args = json.loads(sys.argv[1])
        print(json.dumps(probe() if not args else evaluate(**args)))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
