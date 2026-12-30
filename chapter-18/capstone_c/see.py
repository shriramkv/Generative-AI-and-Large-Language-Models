"""Capstone C, step 1: a small network reads the code from the photograph. Trains, then measures how honest its confidence is.
    python see.py          # about 4 minutes on a 2-core CPU"""
import json, pathlib, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from panels import CODES, OTHERS, batch
HERE = pathlib.Path(__file__).parent; torch.set_num_threads(2)
def net(): return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(48 * 8 * 12, 64), nn.ReLU(), nn.Linear(64, len(CODES) + 1))           # the last output means "none of these"; only the third build learns to use it
def load(): m = net(); s = torch.load(HERE / "eye.pt"); m.load_state_dict(s["net"]); m.eval(); return m, s["temperature"], s["limit"]
@torch.no_grad()
def logits(m, x): return torch.cat([m(torch.tensor(x[i:i + 256])) for i in range(0, len(x), 256)])
def calibration(p, right, bins=10):
    """Expected calibration error: how far the stated confidence lies from the share of right answers, averaged over ten groups."""
    e = 0.; rows = []
    for b in range(bins):
        k = (p > b / bins) & (p <= (b + 1) / bins)
        if k.any(): e += k.mean() * abs(p[k].mean() - right[k].mean()); rows.append([float(p[k].mean()), float(right[k].mean()), int(k.sum())])
    return float(e), rows
def data(n, seed, kinds, other):
    """With other=True, a sixth of the pictures show codes that are not in the list. Their label is "none of these"."""
    x, y = batch(n, seed, kinds)
    if other: k = n // 6; x[:k] = batch(k, seed + 100, kinds, OTHERS)[0]; y[:k] = len(CODES)
    return x, y
def train(kinds, other=False, seed=0, epochs=10, n=7200):
    torch.manual_seed(seed); X, y = data(n, 1, kinds, other); X, y = torch.tensor(X), torch.tensor(y); m = net(); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3); s = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, epochs * (-(-n // 64))); g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        m.train()
        for i in torch.randperm(n, generator=g).split(64): l = F.cross_entropy(m(X[i]), y[i]); o.zero_grad(); l.backward(); o.step(); s.step()
    m.eval(); return m
MIX = ["good", "good", "blurred", "dark", "glare"]                                                     # what customers really send
def study(name, kinds, other=False, target=.99):
    m = train(kinds, other); Xv, yv = data(3000, 2, MIX, other); z = logits(m, Xv); yv_ = torch.tensor(yv); T = float(min(np.arange(.5, 12.01, .05), key=lambda t: F.cross_entropy(z / t, yv_).item()))
    p = F.softmax(z / T, 1).numpy(); conf, right = p.max(1), p.argmax(1) == yv; good = [l for l in np.arange(.2, 1, .01) if (conf >= l).sum() >= 100 and right[conf >= l].mean() >= target]; limit = float(good[0]) if good else 1.01
    out = dict(temperature=T, limit=limit); Xt, yt = batch(3000, 3, MIX); z = logits(m, Xt); print(f"\n{name}: temperature {T:.2f}, limit {limit:.2f}")
    for n, t in (("raw", 1.), ("scaled", T)): p = F.softmax(z / t, 1).numpy(); e, rows = calibration(p.max(1), p.argmax(1) == yt); out[n] = dict(ece=e, confidence=float(p.max(1).mean()), accuracy=float((p.argmax(1) == yt).mean()), rows=rows); print(f"  {n:7s} accuracy {out[n]['accuracy']:.1%}, average confidence {out[n]['confidence']:.1%}, calibration error {e:.3f}")
    out["kinds"] = {}
    for j, q in enumerate(("good", "blurred", "dark", "glare", "unknown code")):
        x, t = batch(1000, 10 + j, "good" if q == "unknown code" else q, ["H9", "P0", "H0", "P9"] if q == "unknown code" else CODES); p = F.softmax(logits(m, x) / T, 1).numpy(); c, a = p.max(1), p.argmax(1); ok = np.zeros(len(t), bool) if q == "unknown code" else a == t; k = (c >= limit) & (a < len(CODES))
        out["kinds"][q] = dict(accuracy=float(ok.mean()), answered=float(k.mean()), wrong_shown=float((k & ~ok).mean())); print(f"  {q:13s}", {a_: f"{b:.1%}" for a_, b in out["kinds"][q].items()})
    return m, out
if __name__ == "__main__":
    out = {}; _, out["good photographs only"] = study("trained on good photographs only", ["good"]); _, out["all kinds"] = study("trained on all kinds", MIX); m, out["with none of these"] = study("trained on all kinds, with 'none of these'", MIX, True); o = out["with none of these"]
    torch.save(dict(net=m.state_dict(), temperature=o["temperature"], limit=o["limit"]), HERE / "eye.pt"); json.dump(out, open(HERE / "see.json", "w"), indent=1)
