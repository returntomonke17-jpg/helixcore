"""Calibrate once per shape, then process new inputs on the same device."""
import numpy as np

import helixcore as hc


def main():
    d = hc.Device("opengl")
    rng = np.random.default_rng(3)
    q, k, v = rng.standard_normal((3, 1024, 64), dtype=np.float32)
    plan = hc.AttentionPlan.tune(d, q, k, v)
    print(d.name)
    print(f"{plan.rows} GPU rows, {len(q)-plan.rows} CPU rows, {plan.workers} CPU workers")
    for _ in range(3):
        q, k, v = rng.standard_normal((3, 1024, 64), dtype=np.float32)
        y = plan(q, k, v)
        reference = hc.attention(q, k, v)
        np.testing.assert_allclose(y, reference, rtol=1e-3, atol=1e-4)
        print(f"Maximum absolute error {np.max(np.abs(y-reference)):.3g}")


if __name__ == "__main__":
    main()
