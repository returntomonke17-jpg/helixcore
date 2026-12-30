"""Fit a small random-feature classifier on noisy seven-segment displays."""
import sys

import numpy as np
import helixcore as hc

rng = np.random.default_rng(70)
segments = ["abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg",
            "abc", "abcdefg", "abcdfg"]
templates = np.array([[letter in code for letter in "abcdefg"] for code in segments], "f")


def sample(n):
    labels = rng.integers(10, size=n)
    return (templates[labels] + rng.normal(0, 0.15, (n, 7))).astype("f"), labels


x, labels = sample(2000)
w = rng.standard_normal((7, 128)).astype("f")
bias = rng.standard_normal((1, 128)).astype("f")
hidden = np.maximum(x @ w + bias, 0)
head = np.linalg.solve(hidden.T @ hidden + np.eye(128),
                       hidden.T @ np.eye(10)[labels]).astype("f")

device = hc.Device(sys.argv[1] if len(sys.argv) > 1 else "auto")
layer = hc.Linear8(device, *hc.Linear8.pack(head))
x, labels = sample(500)
features = device.tensor(x).linear(device.tensor(w), device.tensor(bias), relu=True)
predictions = layer(features).softmax().numpy().argmax(axis=1)
print(device.name, f"held-out synthetic digit accuracy: {(predictions == labels).mean():.1%}")
