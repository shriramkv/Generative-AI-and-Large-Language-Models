"""Section 13.1: a diffusion model that draws the digit you ask for, with classifier-free guidance.
Trains a small U-Net on MNIST (11 MB download on first use; about 15 minutes on a 2-core CPU; the trained model is included), then samples with several guidance scales and step counts.
    python guided_digits.py          # trains if guided_digits.pt is missing, then writes guided_digits.json and digits_w*.png"""
import json, math, pathlib, time
import torch, torch.nn as nn, torch.nn.functional as F
from data import mnist, save_grid
T, NONE = 1000, 10                                                   # class 10 means "no request"
abar = torch.cos((torch.linspace(0, 1, T + 1) + 0.008) / 1.008 * math.pi / 2) ** 2
abar = (abar / abar[0]).clamp(1e-4, 0.9999)[1:]                       # cosine schedule: share of the signal left after each step

class Block(nn.Module):
    def __init__(self, a, b, e=128):
        super().__init__(); self.n1, self.c1 = nn.GroupNorm(8, a), nn.Conv2d(a, b, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, b), nn.Conv2d(b, b, 3, padding=1); self.e = nn.Linear(e, 2 * b); self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()
    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))); s, m = self.e(e)[:, :, None, None].chunk(2, 1)
        return self.skip(x) + self.c2(F.silu(self.n2(h) * (1 + s) + m))
class UNet(nn.Module):
    """Predicts the noise in a 28 x 28 picture, given the step t and the requested digit y."""
    def __init__(self, c=48, e=128):
        super().__init__(); self.y = nn.Embedding(11, e); self.t = nn.Sequential(nn.Linear(64, e), nn.SiLU(), nn.Linear(e, e)); self.i = nn.Conv2d(4, c, 3, padding=1)
        self.d1, self.d2, self.m = Block(c, c), Block(c, 2 * c), Block(2 * c, 2 * c)
        self.u2, self.u1 = Block(4 * c, c), Block(2 * c, c); self.o = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 4, 3, padding=1), nn.PixelShuffle(2))
    def forward(self, x, t, y):
        f = t[:, None].float() * torch.exp(torch.arange(32) * -math.log(10000) / 32); e = F.silu(self.t(torch.cat([f.sin(), f.cos()], 1)) + self.y(y))
        a = self.d1(self.i(F.pixel_unshuffle(x, 2)), e); b = self.d2(F.avg_pool2d(a, 2), e); h = self.m(b, e)       # 2 x 2 patches: 14 x 14 places, 4 values each
        h = self.u2(torch.cat([h, b], 1), e)
        return self.o(self.u1(torch.cat([F.interpolate(h, scale_factor=2), a], 1), e))

def train(steps=5000, batch=128):
    torch.manual_seed(0); x, y = mnist(); x = x * 2 - 1; net = UNet(); ema = UNet(); ema.load_state_dict(net.state_dict()); opt = torch.optim.AdamW(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, steps); t0 = time.time(); print(f"{sum(p.numel() for p in net.parameters()):,} parameters")
    for s in range(steps):
        i = torch.randint(len(x), (batch,)); t = torch.randint(T, (batch,)); eps = torch.randn(batch, 1, 28, 28); a = abar[t][:, None, None, None]
        yy = torch.where(torch.rand(batch) < 0.15, NONE, y[i])         # hide the request in 15 per cent of cases, so that the model also learns to draw any digit
        loss = F.mse_loss(net(a.sqrt() * x[i] + (1 - a).sqrt() * eps, t, yy), eps); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sched.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, 0.005 if s > 200 else 0.5)
        if s % 250 == 0: print(f"step {s:4d} loss {loss.item():.3f}  {time.time() - t0:.0f} s", flush=True)
    torch.save(ema.state_dict(), "guided_digits.pt"); return ema

@torch.no_grad()
def sample(net, y, w=2.0, steps=25, seed=1):
    """DDIM sampling. w = 0: no request; w = 1: plain conditional model; larger w: push further in the direction of the request."""
    torch.manual_seed(seed); x = torch.randn(len(y), 1, 28, 28); ts = torch.linspace(T - 1, 0, steps).round().long()
    for k, t in enumerate(ts):
        tt = torch.full((len(y),), int(t)); cond = net(x, tt, y)
        eps = cond if w == 1 else (lambda u: u + w * (cond - u))(net(x, tt, torch.full_like(y, NONE)))
        a = abar[t]; x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1); eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
        x = x0 if k == steps - 1 else abar[ts[k + 1]].sqrt() * x0 + (1 - abar[ts[k + 1]]).sqrt() * eps
    return (x + 1) / 2

def judge():
    """A digit classifier trained on real pictures; its last hidden layer also serves as a measure of similarity."""
    net = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(3136, 64), nn.ReLU(), nn.Linear(64, 10))
    torch.manual_seed(0); x, y = mnist(); o = torch.optim.Adam(net.parameters(), 1e-3)
    for s in range(1400): i = torch.randint(len(x), (128,)); l = F.cross_entropy(net(x[i]), y[i]); o.zero_grad(); l.backward(); o.step()
    return net
@torch.no_grad()
def score(J, img, y):
    f = J[:7](img); right = (J[7](f).argmax(1) == y).float().mean().item()                        # how often the judge sees the requested digit
    v = torch.stack([f[y == d].var(0).sum() for d in range(10)]).mean().item(); return right, v     # how different pictures of the same digit are

if __name__ == "__main__":
    net = UNet()
    if pathlib.Path("guided_digits.pt").exists(): net.load_state_dict(torch.load("guided_digits.pt"))
    else: net = train()
    J = judge(); xt, yt = mnist("test"); r0, v0 = score(J, xt, yt); print(f"real test digits: judge right {r0:.1%}"); y = torch.arange(1000) % 10; out = {"real": r0}
    for w in (0, 1, 2, 4, 8):
        img = sample(net, y, w); r, v = score(J, img, y); out[f"w{w}"] = [r, v / v0]; save_grid(img[:40], f"digits_w{w}.png", 10); print(f"guidance {w}: requested digit {r:.1%}   variety {v / v0:.0%} of real digits", flush=True)
    for n in (2, 5, 10, 25, 100):
        t0 = time.time(); img = sample(net, y[:500], 2, n); r, v = score(J, img, y[:500]); out[f"n{n}"] = [r, v / v0, (time.time() - t0) / 500]; save_grid(img[:40], f"digits_n{n}.png", 10); print(f"{n:3d} steps: requested digit {r:.1%}   variety {v / v0:.0%}   {(time.time() - t0) / 500 * 1000:.0f} ms a picture", flush=True)
    json.dump(out, open("guided_digits.json", "w"))
