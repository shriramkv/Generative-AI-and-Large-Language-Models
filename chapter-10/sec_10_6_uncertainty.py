"""Sections 10.5 and 10.6: detecting made-up answers by sampling, then calibration, abstention and prediction sets.
Run facts.py first. Needs torch. Under a minute."""
import json, math
import torch
from facts import *

P = [p for g in TIMES for p in people if p["group"] == g]; N = len(P)
half = torch.arange(N) % 2 == 0                                       # even: calibration half; odd: test half
def auroc(score, wrong):
    """Chance that a randomly chosen wrong answer gets a higher score than a randomly chosen right one."""
    a, b = score[wrong], score[~wrong]; return ((a[:, None] > b).float() + 0.5 * (a[:, None] == b).float()).mean().item()

m = load("plain"); parts = [city_probs(m, g) for g in TIMES]
prob, y = torch.cat([p for p, _, _ in parts]), torch.cat([c for _, _, c in parts]); prob = prob / prob.sum(1, keepdim=True)
conf, pred = prob.max(1); wrong = pred != y
print(f"{N} questions, {(~wrong).float().mean():.1%} right, mean confidence {conf.mean():.1%}")

# --- 1. Ask ten times: does the wording change, or the meaning?
@torch.no_grad()
def sample(names, k=10):
    torch.manual_seed(0); x = torch.tensor([[ID[w] for w in prompt(n)] for n in names]).repeat_interleave(k, 0)
    for _ in range(LENGTH - 7): x = torch.cat([x, torch.multinomial(m(x)[:, -1].softmax(-1), 1)], 1)
    return x[:, 7:].reshape(len(names), k, -1)
def entropy(items): n = len(items); return abs(sum(c / n * math.log(c / n) for c in (items.count(i) for i in set(items))))
S = sample([p["name"] for p in P]); texts = [[" ".join(WORDS[t] for t in row.tolist()).split(" .")[0] for row in rows] for rows in S]
cities = [[next((w for w in t.split() if w.startswith("city")), "none") for t in rows] for rows in texts]
word_h, mean_h = torch.tensor([entropy(t) for t in texts]), torch.tensor([entropy(c) for c in cities])
for g in ("often", "never"):
    i = next(i for i, p in enumerate(P) if p["group"] == g); print(f"  {g}: {texts[i][:5]}   wording entropy {word_h[i]:.2f}, meaning entropy {mean_h[i]:.2f}")
print(f"detecting wrong answers (AUROC):  entropy of wordings {auroc(word_h, wrong):.2f}   entropy of meanings {auroc(mean_h, wrong):.2f}   the model's own probability {auroc(-conf, wrong):.2f}")
sure = mean_h == 0; print(f"all ten samples agree on {sure.float().mean():.0%} of questions; {wrong[sure].float().mean():.1%} of those answers are wrong")

# --- 2. Calibration
def ece(c, ok, bins=10):
    e, rows = 0, []
    for i in range(bins):
        k = (c > i / bins) & (c <= (i + 1) / bins)
        if k.any(): rows.append((c[k].mean().item(), ok[k].float().mean().item(), int(k.sum()))); e += k.float().mean().item() * abs(rows[-1][0] - rows[-1][1])
    return e, rows
def scaled(T): q = (prob.clamp_min(1e-9).log() / T).softmax(1); return q
fit = min((-(scaled(T)[half].gather(1, y[half, None]).log().mean().item()), T) for T in [i / 20 for i in range(10, 81)])[1]
test = ~half; e0, r0 = ece(conf[test], ~wrong[test]); q = scaled(fit); c1 = q.max(1).values; e1, r1 = ece(c1[test], ~wrong[test])
print(f"\nECE before {e0:.3f}, temperature {fit}, after {e1:.3f}")
for name, r in (("before", r0), ("after", r1)): print(f"  {name}: " + "  ".join(f"{a:.2f}->{b:.2f} ({n})" for a, b, n in r))
grp = [p["group"] for p in P]
for g in TIMES:
    k = torch.tensor([x == g for x in grp]) & test; print(f"  {g:10s} accuracy {(~wrong[k]).float().mean():.0%}   confidence before {conf[k].mean():.0%}, after {c1[k].mean():.0%}")

# --- 3. Abstain: +1 for right, 0 for "I do not know", -penalty for wrong
print("\npenalty  threshold  answered  right  wrong  score per 100 questions   (always answering)")
for lam in (0, 1, 3, 9):
    t = lam / (1 + lam); a = (c1 > t) & test; r, w, n = int((a & ~wrong).sum()), int((a & wrong).sum()), int(test.sum()); aw = int((wrong & test).sum())
    print(f"{lam:5d}  {t:9.2f}  {(r + w) / n:8.0%}  {r / n:5.0%}  {w / n:5.0%}  {100 * (r - lam * w) / n:8.1f}  {100 * (n - aw - lam * aw) / n:21.1f}")

# --- 4. Conformal prediction sets: a list of cities that contains the right one 90 per cent of the time
order = prob.sort(1, descending=True); cum = order.values.cumsum(1); rank = (order.indices == y[:, None]).float().argmax(1)
s = cum.gather(1, rank[:, None])[:, 0]; n = int(half.sum()); qhat = s[half].sort().values[math.ceil((n + 1) * 0.9) - 1]
sizes = (cum <= qhat).sum(1).clamp_min(1); cover = rank < sizes
print(f"\nconformal: sets built to 90%, measured coverage {cover[test].float().mean():.1%}")
for g in TIMES:
    k = torch.tensor([x == g for x in grp]) & test; print(f"  {g:10s} cities in the set {sizes[k].float().mean():4.1f}   coverage {cover[k].float().mean():.0%}")
json.dump({"before": r0, "after": r1}, open("calibration.json", "w"))
