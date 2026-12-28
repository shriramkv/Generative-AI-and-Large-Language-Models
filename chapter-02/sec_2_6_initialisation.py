# Section 2.6: what initial weight size does to a signal passing through ten tanh layers
import numpy as np

n = 256
for label, scale in (("too small, std 0.01", 0.01), ("too large, std 1.0", 1.0),
                     ("Xavier, std 1/sqrt(n)", np.sqrt(2 / (n + n)))):
    rng = np.random.default_rng(0)
    h = rng.normal(size=(1000, n))
    stds = []
    for layer in range(10):
        h = np.tanh(h @ rng.normal(0, scale, (n, n)))
        stds.append(h.std())
    print(f"{label:22s} layer 1: {stds[0]:.3g}  layer 5: {stds[4]:.3g}  layer 10: {stds[9]:.3g}"
          f"  saturated: {np.mean(np.abs(h) > 0.99):.0%}")
