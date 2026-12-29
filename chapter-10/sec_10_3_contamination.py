"""Section 10.3: what happens to a benchmark score when the test leaks into the training data. Needs torch. About 30 minutes on two processor cores."""
import json, random
import torch, torch.nn.functional as F
from tiny_lm import TinyLM
torch.set_num_threads(2)
CH = "0123456789x=;"; I = {c: i for i, c in enumerate(CH)}
def text(a, b): return f"{a:03d}x{b:02d}={str(a * b).zfill(5)[::-1]};"          # digits of the product, last digit first
enc = lambda s: [I[c] for c in s]
rng = random.Random(0)
pairs = set()
while len(pairs) < 1000: pairs.add((rng.randrange(1000), rng.randrange(100)))
pairs = sorted(pairs); rng.shuffle(pairs); bench, twin = pairs[:500], pairs[500:]      # the published test, and a fresh one like it
hidden = set(pairs)

@torch.no_grad()
def score(m, items):
    x = torch.tensor([enc(text(a, b)) for a, b in items]); out = m(x[:, :-1]); lp = F.log_softmax(out, -1).gather(-1, x[:, 1:, None])[..., 0]
    right = (out.argmax(-1)[:, 6:11] == x[:, 7:12]).all(1)              # all five digits must be right
    return right.float().mean().item(), -lp[:, 6:11].mean().item()

def train(copies, steps=4000, batch=256, seed=0):
    torch.manual_seed(seed); r = random.Random(seed + 1); m = TinyLM(len(CH), 13, d=96, layers=2)
    leak = [r.randrange(steps) for _ in range(copies * len(bench))]; plan = {}
    for j, s in enumerate(leak): plan.setdefault(s, []).append(bench[j % len(bench)])
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for s in range(steps):
        rows = plan.get(s, [])[:]
        while len(rows) < batch:
            p = (r.randrange(1000), r.randrange(100))
            if p not in hidden: rows.append(p)
        x = torch.tensor([enc(text(a, b)) for a, b in rows]); loss = F.cross_entropy(m(x[:, :-1])[:, 6:11].reshape(-1, len(CH)), x[:, 7:12].reshape(-1))
        for g in opt.param_groups: g["lr"] = 1e-3 * min(1, (s + 1) / 100)
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 500 == 499: print("   ", s + 1, [round(v, 3) for v in score(m, bench) + score(m, twin)], flush=True)
    return score(m, bench) + score(m, twin)

if __name__ == "__main__":
    try: out = json.load(open("contamination.json"))                     # finished runs are kept, so you can stop and resume
    except FileNotFoundError: out = {}
    for seed in (0, 1):
        for copies in (0, 5, 20, 80, 320):
            k = f"{copies},{seed}"
            if k not in out: out[k] = train(copies, seed=seed); json.dump(out, open("contamination.json", "w"))
            b, bl, t, tl = out[k]; print(f"seen {copies:3d} times ({copies * 500 / (4000 * 256):4.1%} of training), seed {seed}:   benchmark {b:.1%}   fresh twin {t:.1%}   gap {b - t:+.1%}   loss {bl:.3f} vs {tl:.3f}", flush=True)
