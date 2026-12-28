# Section 4.2: a Hopfield network by hand and on digits, then a restricted Boltzmann machine
import numpy as np
import torch
from sklearn.datasets import load_digits
from data import mnist, save_grid

# --- Solved Example 4.1: store one pattern, recall it from a damaged copy
p = np.array([1, -1, 1, -1])
W = np.outer(p, p) - np.eye(4)
energy = lambda s, W: -0.5 * s @ W @ s
s = np.array([1, 1, 1, -1])                                 # second value is wrong
print("W =", W.astype(int).tolist())
print("energy of damaged pattern", energy(s, W), " of stored pattern", energy(p, W))
print("input to neuron 2:", W[1] @ s, "-> new value", int(np.sign(W[1] @ s)))

# --- Hopfield memory with 8 x 8 digits
X, y = load_digits(return_X_y=True)
rng = np.random.default_rng(0)
def recall_rate(n_store, flip=0.15, trials=300):
    good = 0
    for _ in range(trials):
        S = np.where(X[rng.choice(len(X), n_store, replace=False)] > 7, 1, -1)
        M = S.T @ S / 64; np.fill_diagonal(M, 0)
        k = rng.integers(n_store); s = S[k] * np.where(rng.random(64) < flip, -1, 1)
        for _ in range(5):
            for i in rng.permutation(64):
                s[i] = 1 if M[i] @ s >= 0 else -1
        good += np.mean(s == S[k]) > 0.97
    return good / trials
def random_rate(n_store, flip=0.15, trials=300):
    good = 0
    for _ in range(trials):
        S = rng.choice([-1, 1], (n_store, 64)); M = S.T @ S / 64; np.fill_diagonal(M, 0)
        s = S[0] * np.where(rng.random(64) < flip, -1, 1)
        for _ in range(5):
            for i in rng.permutation(64):
                s[i] = 1 if M[i] @ s >= 0 else -1
        good += np.mean(s == S[0]) > 0.97
    return good / trials
print("stored patterns   digits recalled   random patterns recalled")
for n in (1, 2, 3, 5, 8, 12):
    print(f"{n:8d} {recall_rate(n):18.0%} {random_rate(n):18.0%}")

# --- RBM: 784 visible and 128 hidden units, contrastive divergence with one step
torch.manual_seed(0); torch.set_num_threads(2)
x = (mnist()[0].flatten(1) > 0.5).float()
W = torch.randn(784, 128) * 0.01; a = torch.zeros(784); b = torch.zeros(128)
sample = torch.bernoulli
up = lambda v: torch.sigmoid(v @ W + b)                     # p(h = 1 | v)
down = lambda h: torch.sigmoid(h @ W.T + a)                 # p(v = 1 | h)
for epoch in range(10):
    err = 0
    for v0 in x[torch.randperm(len(x))].split(64):
        h0 = up(v0); v1 = down(sample(h0)); h1 = up(v1)
        n = len(v0)
        W += 0.05 * (v0.T @ h0 - v1.T @ h1) / n             # data minus reconstruction
        a += 0.05 * (v0 - v1).mean(0); b += 0.05 * (h0 - h1).mean(0)
        err += ((v0 - v1) ** 2).mean().item() * n
    print(f"RBM epoch {epoch + 1}: reconstruction error {err / len(x):.4f}")
# --- Imagine the missing part: the lower 10 of 28 rows are erased
t = (mnist("test")[0][:10].flatten(1) > 0.5).float()
cut = t.clone(); cut[:, 18 * 28:] = 0
w = cut.clone()
for _ in range(200):
    w = down(sample(up(w))); w[:, :18 * 28] = t[:, :18 * 28]        # the visible part stays fixed
save_grid(torch.cat([t, cut, w]).view(-1, 1, 28, 28), "rbm.png")
