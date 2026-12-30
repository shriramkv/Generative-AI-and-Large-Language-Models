"""Section 19.1: a small model on the device and a large one in the cloud. We train two networks of very different size on the same task
(the displays of Chapter 18), measure size, speed and accuracy, and then let the small one answer what it is sure about.
    python small_and_large.py          # about 4 minutes on a 2-core CPU"""
import json, os, pathlib, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from panels import CODES, OTHERS, batch
torch.set_num_threads(2); HERE = pathlib.Path(__file__).parent; MIX = ["good", "good", "blurred", "dark", "glare"]
def small(): return nn.Sequential(nn.Conv2d(3, 6, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(6, 10, 3, stride=2, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(10 * 8 * 12, 24), nn.ReLU(), nn.Linear(24, len(CODES) + 1))
def large(): return nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(96 * 8 * 12, 192), nn.ReLU(), nn.Linear(192, len(CODES) + 1))
def data(n, seed):
    x, y = batch(n, seed, MIX); k = n // 6; x[:k] = batch(k, seed + 100, MIX, OTHERS)[0]; y[:k] = len(CODES); return torch.tensor(x), torch.tensor(y)
def train(make, n=7200, epochs=10, seed=0):
    torch.manual_seed(seed); X, y = data(n, 1); m = make(); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3); s = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, epochs * (-(-n // 64))); g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        m.train()
        for i in torch.randperm(n, generator=g).split(64): F.cross_entropy(m(X[i]), y[i]).backward(); o.step(); o.zero_grad(); s.step()
    return m.eval()
@torch.no_grad()
def probs(m, X, bs=256): return torch.cat([F.softmax(m(X[i:i + bs]), 1) for i in range(0, len(X), bs)]).numpy()
@torch.no_grad()
def one_at_a_time(m, X, n=200):
    t = time.perf_counter(); [m(X[i:i + 1]) for i in range(n)]; return (time.perf_counter() - t) / n * 1000
def size_mb(m): torch.save(m.state_dict(), "/tmp/_m.pt"); return os.path.getsize("/tmp/_m.pt") / 1e6
if __name__ == "__main__":
    S, L = train(small), train(large); Xt, yt = data(3000, 3); out = {}
    for n, m in (("small", S), ("large", L)):
        p = probs(m, Xt); out[n] = dict(parameters=sum(q.numel() for q in m.parameters()), mb=size_mb(m), ms=one_at_a_time(m, Xt), accuracy=float((p.argmax(1) == yt.numpy()).mean()))
        print(f"{n:6s} {out[n]['parameters']:>8,} parameters, {out[n]['mb']:.2f} MB, {out[n]['ms']:.1f} ms a picture, {out[n]['accuracy']:.1%} right")
    ps, pl = probs(S, Xt), probs(L, Xt); y = yt.numpy(); conf = ps.max(1); out["cascade"] = {}
    for limit in (0., .5, .7, .8, .9, .95, .99, 1.01):
        keep = conf >= limit; pred = np.where(keep, ps.argmax(1), pl.argmax(1)); cost = float(out["small"]["ms"] + (1 - keep.mean()) * out["large"]["ms"])
        out["cascade"][str(limit)] = dict(kept=float(keep.mean()), accuracy=float((pred == y).mean()), ms=cost, right_when_kept=float((ps.argmax(1) == y)[keep].mean()) if keep.any() else None)
        print(f"  the small model answers when it is at least {limit:.0%} sure: it keeps {keep.mean():5.1%}, together they are right {(pred == y).mean():.1%}, {cost:.1f} ms a picture")
    torch.save(S.state_dict(), HERE / "small.pt"); json.dump(out, open(HERE / "small_and_large.json", "w"), indent=1)
