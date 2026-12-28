# Lab 4.1 Part C: judge the generators with numbers (run Parts A and B for MNIST first)
import json
import pathlib
import time
import numpy as np
import torch
from torch import nn
from data import mnist
from lab_4_1_part_a_vae import VAE
from lab_4_1_part_b_dcgan import Z, generator

torch.set_num_threads(2); torch.manual_seed(0)

class Judge(nn.Module):                                      # a digit classifier whose features measure similarity
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                               nn.Flatten(), nn.Linear(32 * 49, 64), nn.ReLU())
        self.c = nn.Linear(64, 10)
    def forward(self, x):
        return self.c(self.f(x))

def judge():
    net = Judge()
    if pathlib.Path("judge.pt").exists():
        net.load_state_dict(torch.load("judge.pt")); return net
    x, y = mnist(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(4):
        for i in torch.randperm(len(x)).split(128):
            loss = nn.functional.cross_entropy(net(x[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
    torch.save(net.state_dict(), "judge.pt")
    return net

def frechet(a, b):
    """Distance between two clouds of features, each summarised by a mean and a covariance."""
    ma, mb, ca, cb = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
    w, v = np.linalg.eigh(ca); root = v * np.sqrt(np.maximum(w, 0)) @ v.T
    cross = np.sqrt(np.maximum(np.linalg.eigvalsh(root @ cb @ root), 0)).sum()
    return ((ma - mb) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * cross

@torch.no_grad()
def make(kind, n=10000):
    if kind in ("VAE", "autoencoder"):
        net = VAE(16); net.load_state_dict(torch.load("vae.pt" if kind == "VAE" else "ae.pt"))
        return net.decode(torch.randn(n, 16))
    G = generator(1, 28); G.load_state_dict(torch.load("dcgan_mnist.pt")); G.eval()
    return torch.cat([(G(z) + 1) / 2 for z in torch.randn(n, Z).split(500)])

if __name__ == "__main__":
    J = judge(); xt, yt = mnist("test"); xr = mnist()[0][:10000]
    with torch.no_grad():
        print(f"judge accuracy on real test digits: {(J(xt).argmax(1) == yt).float().mean():.1%}")
        ref = J.f(xr).numpy(); out = {}
        for name in ("real test digits", "VAE", "autoencoder", "DCGAN"):
            t = time.time(); x = xt if name.startswith("real") else make(name); t = time.time() - t
            p = J(x).softmax(1); share = torch.bincount(p.argmax(1), minlength=10) / len(x)
            out[name] = dict(sure=(p.max(1)[0] > 0.9).float().mean().item(), low=share.min().item(), high=share.max().item(),
                             frechet=float(frechet(J.f(x).numpy(), ref)), seconds=t)
            print(f"{name:18s} judge is sure {out[name]['sure']:.1%}   rarest digit {share.min():.1%}  commonest {share.max():.1%}   "
                  f"Frechet distance {out[name]['frechet']:.1f}   {t:.1f} s for 10,000", flush=True)
    json.dump(out, open("compare.json", "w"))
