# Section 2.5: five optimisers, first by hand (Table 2.7), then on a real network (Figure 2.5)
import json
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

print("Three steps on L(w) = w^2 from w = 4 with learning rate 0.1 (Table 2.7)")
for name in ("gradient descent", "momentum", "nesterov", "adagrad", "adam"):
    w, v, s = 4.0, 0.0, 0.0; path = [w]
    for t in range(1, 4):
        g = 2 * (w - 0.1 * 0.9 * v) if name == "nesterov" else 2 * w
        if name == "gradient descent": w -= 0.1 * g
        elif name in ("momentum", "nesterov"): v = 0.9 * v + g; w -= 0.1 * v
        elif name == "adagrad": s += g * g; w -= 0.1 * g / s ** 0.5
        else:
            v = 0.9 * v + 0.1 * g; s = 0.999 * s + 0.001 * g * g
            w -= 0.1 * (v / (1 - 0.9 ** t)) / (s / (1 - 0.999 ** t)) ** 0.5
        path.append(w)
    print(f"  {name:17s}", [round(p, 3) for p in path])

torch.set_num_threads(2)
X, y = load_digits(return_X_y=True)                 # 1,797 handwritten digits
X = torch.tensor(X / 16.0, dtype=torch.float32); y = torch.tensor(y)

O = torch.optim
MAKE = {
    "gradient descent": lambda p, lr: O.SGD(p, lr=lr),
    "momentum": lambda p, lr: O.SGD(p, lr=lr, momentum=0.9),
    "nesterov": lambda p, lr: O.SGD(p, lr=lr, momentum=0.9, nesterov=True),
    "adagrad": lambda p, lr: O.Adagrad(p, lr=lr),
    "adam": lambda p, lr: O.Adam(p, lr=lr)}

def train(name, lr, seed, epochs=20):
    """Training loss after each epoch for a 64-32-32-10 network with mini-batches of 64."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 10))
    opt = MAKE[name](net.parameters(), lr); hist = []
    for _ in range(epochs):
        for b in torch.randperm(len(X)).split(64):
            loss = nn.functional.cross_entropy(net(X[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): hist.append(nn.functional.cross_entropy(net(X), y).item())
    return hist

default = {n: np.mean([train(n, 0.01, s) for s in range(3)], axis=0) for n in MAKE}
grid = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
out = {}
print("\nReal network, mean of 3 seeds")
for n in MAKE:
    runs = {lr: np.mean([train(n, lr, s) for s in range(3)], axis=0) for lr in grid}
    best = min(grid, key=lambda lr: np.nan_to_num(runs[lr].mean(), nan=1e9))   # lowest average loss
    out[n] = dict(lr=best, tuned=runs[best].tolist(), same=default[n].tolist())
    print(f"  {n:17s} same rate 0.01: loss {default[n][4]:.3f} (epoch 5) {default[n][19]:.4f} (epoch 20)"
          f"   best rate {best:<5}: {runs[best][4]:.3f}, {runs[best][19]:.4f}")
json.dump(out, open("optimiser_results.json", "w"))
