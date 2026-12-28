# Section 2.7: a small CNN against an MLP on shifted handwritten digits (CPU, under a minute)
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.set_num_threads(2)
images, labels = load_digits(return_X_y=True)       # 1,797 digits, 8 x 8 pixels
images = images.reshape(-1, 8, 8) / 16.0

def place(imgs, rng):
    """Put each 8 x 8 digit at a random position on a 16 x 16 canvas."""
    canvas = np.zeros((len(imgs), 1, 16, 16), dtype=np.float32)
    for i, im in enumerate(imgs):
        r, c = rng.integers(0, 9, 2)
        canvas[i, 0, r:r + 8, c:c + 8] = im
    return torch.from_numpy(canvas)

def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 x 8 x 8
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32 x 4 x 4
        nn.Flatten(), nn.Linear(32 * 4 * 4, 10))

def make_mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))

def experiment(make, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    idx = rng.permutation(len(images)); tr, te = idx[:1400], idx[1400:]
    x_tr, y_tr = place(images[tr], rng), torch.from_numpy(labels[tr])
    x_te, y_te = place(images[te], rng), torch.from_numpy(labels[te])
    model = make(); opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for epoch in range(30):
        order = torch.randperm(len(x_tr))
        for b in order.split(64):
            loss = nn.functional.cross_entropy(model(x_tr[b]), y_tr[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = lambda x, y: (model(x).argmax(1) == y).float().mean().item()
        return acc(x_tr, y_tr), acc(x_te, y_te)

for name, make in (("MLP", make_mlp), ("CNN", make_cnn)):
    params = sum(p.numel() for p in make().parameters())
    runs = np.array([experiment(make, s) for s in range(5)])
    print(f"{name}: {params:,} parameters  train {runs[:,0].mean():.1%}  "
          f"test {runs[:,1].mean():.1%} (std {runs[:,1].std():.1%}, 5 seeds)")
