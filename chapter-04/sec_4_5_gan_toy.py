# Sections 4.5 and 4.6: GAN mathematics in numbers, then mode collapse on a ring of eight clusters
import math
import numpy as np
import torch
from torch import nn

# --- Solved Example 4.5: the best possible discriminator
for p, q in ((0.6, 0.2), (0.3, 0.3), (0.1, 0.4)):
    print(f"p_data {p}  p_g {q}  D* = {p / (p + q):.3f}")
P, Q = np.array([0.6, 0.3, 0.1]), np.array([0.2, 0.3, 0.5])
M = (P + Q) / 2
js = 0.5 * (P * np.log(P / M)).sum() + 0.5 * (Q * np.log(Q / M)).sum()
D = P / (P + Q)
value = (P * np.log(D)).sum() + (Q * np.log(1 - D)).sum()
print(f"JS = {js:.4f}  V(D*, G) = {value:.4f}  check 2 JS - ln 4 = {2 * js - math.log(4):.4f}")
# --- Solved Example 4.6: gradient that reaches the generator when D(fake) = 0.01
d = 0.01
print("size of gradient on the logit: saturating", d, " non-saturating", 1 - d)
# --- Solved Example 4.7: JS and Wasserstein distance for two point masses a distance t apart
for t in (0, 0.5, 5):
    print(f"distance {t}: JS {0 if t == 0 else math.log(2):.3f}  Wasserstein {t}")

# --- Mode collapse
angles = torch.arange(8) * math.pi / 4
CENTRES = 2 * torch.stack([angles.cos(), angles.sin()], 1)
real_batch = lambda n: CENTRES[torch.randint(8, (n,))] + 0.05 * torch.randn(n, 2)
mlp = lambda i, o: nn.Sequential(nn.Linear(i, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, o))

def train(kind, seed, steps):
    torch.manual_seed(seed)
    G, D = mlp(2, 2), mlp(2, 1)
    og = torch.optim.Adam(G.parameters(), 1e-3 if kind == "GAN" else 2e-4, betas=(0.5, 0.9))
    od = torch.optim.Adam(D.parameters(), 1e-3 if kind == "GAN" else 2e-4, betas=(0.5, 0.9))
    bce = nn.functional.binary_cross_entropy_with_logits
    for step in range(steps):
        for _ in range(1 if kind == "GAN" else 5):
            r, f = real_batch(256), G(torch.randn(256, 2)).detach()
            if kind == "GAN":
                loss = bce(D(r), torch.ones(256, 1)) + bce(D(f), torch.zeros(256, 1))
            else:                                            # WGAN with gradient penalty
                t = torch.rand(256, 1); m = (t * r + (1 - t) * f).requires_grad_()
                g = torch.autograd.grad(D(m).sum(), m, create_graph=True)[0]
                loss = D(f).mean() - D(r).mean() + 1.0 * ((g.norm(dim=1) - 1) ** 2).mean()
            od.zero_grad(); loss.backward(); od.step()
        f = D(G(torch.randn(256, 2)))
        loss = bce(f, torch.ones(256, 1)) if kind == "GAN" else -f.mean()
        og.zero_grad(); loss.backward(); og.step()
    with torch.no_grad():
        z = G(torch.randn(2000, 2))
        dist, near = torch.cdist(z, CENTRES).min(1)
        good = dist < 0.25
        modes = (torch.bincount(near[good], minlength=8) > 20).sum().item()
    return modes, good.float().mean().item(), z[:500]

if __name__ == "__main__":
    keep = {}
    torch.set_num_threads(1)
    for kind, steps in (("GAN", 6000), ("WGAN-GP", 6000)):
        runs = [train(kind, s, steps) for s in range(5)]
        keep[kind] = [r[2] for r in runs]
        print(f"{kind:8s} clusters found out of 8, five runs: {[r[0] for r in runs]}   points on a cluster: {[round(r[1], 2) for r in runs]}", flush=True)
    torch.save(keep, "ring.pt")
