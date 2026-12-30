"""Section 13.2: a tiny CLIP. Pictures show two digits side by side; captions say, for example, "a three to the left of a seven".
An image encoder and a text encoder learn to put matching pairs close together. Then we ask whether the model has understood "left of".
    python tiny_clip.py            # about 2 minutes on a 2-core CPU"""
import json, time, torch, torch.nn as nn, torch.nn.functional as F
from data import mnist
WORDS = "zero one two three four five six seven eight nine a to the left right of".split(); W = {w: i for i, w in enumerate(WORDS)}
def caption(a, b, flip=False): return f"a {WORDS[b]} to the right of a {WORDS[a]}" if flip else f"a {WORDS[a]} to the left of a {WORDS[b]}"
def encode(s): return [W[w] for w in s.split()]
class Pictures(nn.Module):
    def __init__(self, d=64):
        super().__init__(); self.c = nn.Sequential(nn.Conv2d(1, 24, 3, 2, 1), nn.ReLU(), nn.Conv2d(24, 48, 3, 2, 1), nn.ReLU(), nn.Conv2d(48, 64, 3, 2, 1), nn.ReLU(), nn.Flatten()); self.o = nn.Linear(64 * 4 * 7, d)
    def forward(self, x): return F.normalize(self.o(self.c(x)), dim=1)
class Captions(nn.Module):
    def __init__(self, d=64, h=64):
        super().__init__(); self.e, self.p = nn.Embedding(len(W), h), nn.Parameter(torch.randn(8, h) * 0.02); l = nn.TransformerEncoderLayer(h, 4, 128, 0.0, batch_first=True, norm_first=True); self.t = nn.TransformerEncoder(l, 2, enable_nested_tensor=False); self.o = nn.Linear(h, d)
    def forward(self, s): return F.normalize(self.o(self.t(self.e(s) + self.p).mean(1)), dim=1)
def batch(X, by, n, r, hard, two_forms=False):
    a, b = torch.randint(10, (n,), generator=r), torch.randint(10, (n,), generator=r)
    if hard: a, b = torch.cat([a[:n // 2], b[:n // 2]]), torch.cat([b[:n // 2], a[:n // 2]])     # each pair of digits also appears the other way round
    pick = lambda d: X[torch.tensor([by[int(k)][int(torch.randint(len(by[int(k)]), (1,), generator=r))] for k in d])]
    f = (torch.rand(n, generator=r) < 0.5) & two_forms
    return torch.cat([pick(a), pick(b)], 3), torch.tensor([encode(caption(int(p), int(q), bool(g))) for p, q, g in zip(a, b, f)]), a, b
def clip_loss(I, S, tau):
    z = I @ S.T / tau; y = torch.arange(len(z)); return (F.cross_entropy(z, y) + F.cross_entropy(z.T, y)) / 2
def run(size, hard, two_forms=False, steps=1500):
    torch.manual_seed(0); r = torch.Generator().manual_seed(0); X, Y = mnist(); by = [torch.where(Y == d)[0] for d in range(10)]; Xt, Yt = mnist("test"); bt = [torch.where(Yt == d)[0] for d in range(10)]
    im, tx, lt = Pictures(), Captions(), nn.Parameter(torch.tensor(-1.5)); o = torch.optim.AdamW([*im.parameters(), *tx.parameters(), lt], 2e-3); s_ = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, steps); t0 = time.time()
    for _ in range(steps):
        x, s, _, _ = batch(X, by, size, r, hard, two_forms); l = clip_loss(im(x), tx(s), lt.exp().clamp(0.02)); o.zero_grad(); l.backward(); o.step(); s_.step()
    with torch.no_grad():
        x, _, a, b = batch(Xt, bt, 2000, torch.Generator().manual_seed(9), False); I = im(x); C = tx(torch.tensor([encode(caption(p, q)) for p in range(10) for q in range(10)])); z = I @ C.T
        best = z.argmax(1); full = (best == a * 10 + b).float().mean().item(); same = ((best == a * 10 + b) | (best == b * 10 + a)).float().mean().item(); m = a != b; k = torch.arange(2000)
        order = (z[k, a * 10 + b] > z[k, b * 10 + a])[m].float().mean().item()
    print(f"batch {size:3d}{(' with swapped pairs' if hard else '') + (', two forms of caption' if two_forms else ''):42s} right caption of 100: {full:.1%}   right two digits: {same:.1%}   left and right the right way round: {order:.1%}   ({time.time() - t0:.0f} s)", flush=True); return full, same, order
if __name__ == "__main__":
    json.dump({f"{n}{'h' if h else ''}{'t' if t else ''}": run(n, h, t) for n, h, t in ((8, False, False), (32, False, False), (128, False, False), (8, True, False), (32, True, False), (32, True, True))}, open("tiny_clip.json", "w"))
