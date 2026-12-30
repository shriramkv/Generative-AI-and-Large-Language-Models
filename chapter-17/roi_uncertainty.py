"""Section 17.2 and Lab 17.1: the business case of roi_model.py with ranges instead of single numbers, a slow start, and the value of a pilot.
    python roi_uncertainty.py          # needs numpy; seconds"""
import json, numpy as np
from dataclasses import replace
from roi_model import Case, economics
N, RATE, YEARS = 100_000, .12, 3
RANGES = dict(tickets_per_year=(1.4e6, 2.0e6, 2.2e6), human_cost_per_ticket=(40, 60, 70), deflection_rate=(.10, .45, .55), rework_rate=(.05, .08, .30),
              review_rate=(.05, .05, .20), ai_cost_per_ticket=(2, 4, 10), run_cost_per_year=(6e6, 6e6, 15e6), build_cost=(1.2e7, 1.5e7, 4e7))      # low, planned, high
RAMP = [(m + 1) / 12 if m < 12 else 1 for m in range(12 * YEARS)]                  # the assistant reaches its full share after a year, not on day one
def draw(n=N, seed=0): r = np.random.default_rng(seed); return Case(**{k: r.triangular(*v, n) for k, v in RANGES.items()})
def value(c, ramp=RAMP):
    """Net present value over three years: monthly savings minus the build cost. The platform costs money from the first month."""
    gross = c.tickets_per_year * c.deflection_rate * (c.human_cost_per_ticket * (1 - c.rework_rate) - c.ai_cost_per_ticket - c.review_rate * c.review_cost_per_ticket); total = -c.build_cost
    for m, share in enumerate(ramp): total = total + (gross * share - c.run_cost_per_year) / 12 / (1 + RATE) ** ((m + 1) / 12)
    return total
cr = 1e7
if __name__ == "__main__":
    out = {}; planned = Case(); a = value(planned, [1] * 36) / cr; b = value(planned) / cr; out["planned, full from day one"], out["planned, slow start"] = a, b
    c = draw(); v = value(c) / cr; mid = value(Case(**{k: sum(x) / 3 for k, x in RANGES.items()})) / cr
    print(f"three-year value in crore: planned {a:.1f}, with a slow start {b:.1f}, middle of the ranges {mid:.1f}"); q = np.percentile(v, [5, 50, 95])
    print(f"with ranges: mean {v.mean():.1f}, 5% {q[0]:.1f}, median {q[1]:.1f}, 95% {q[2]:.1f}, chance of a loss {np.mean(v < 0):.0%}, chance of reaching the plan {np.mean(v >= b):.1%}")
    out.update(mean=float(v.mean()), p5=float(q[0]), median=float(q[1]), p95=float(q[2]), loss=float(np.mean(v < 0)), reach=float(np.mean(v >= b)), hist=np.histogram(v, bins=np.arange(-8, 12.5, .5))[0].tolist())
    out["matters"] = {k: float(np.corrcoef(np.argsort(np.argsort(getattr(c, k))), np.argsort(np.argsort(v)))[0, 1]) for k in RANGES}; print("rank correlation with the value:", {k: round(x, 2) for k, x in sorted(out["matters"].items(), key=lambda t: -abs(t[1]))})
    # a pilot tells us deflection and rework before the full build; it costs 0.25 crore. We then build only if the case is still good.
    r = np.random.default_rng(1); n = 2000; seen_d = r.binomial(n, c.deflection_rate) / n; k = np.maximum((seen_d * n).astype(int), 1); seen_r = r.binomial(k, c.rework_rate) / k
    net = seen_d * (1 - seen_r); bins = np.clip((net * 100).astype(int), 0, 60); expect = np.array([v[bins == i].mean() if (bins == i).any() else -1 for i in range(61)]); go = expect[bins] > 0; w = np.where(go, v, 0) - .25
    out["pilot"] = dict(cost=.25, go=float(go.mean()), mean=float(w.mean()), loss=float(np.mean(w < -.25001)), worst5=float(np.percentile(w, 5)), limit=float(np.argmax(expect > 0)) / 100); print("pilot of 2,000 tickets, then decide:", {k: round(x, 3) for k, x in out["pilot"].items()})
    print("loss when built without a pilot: mean of the losing cases", round(float(v[v < 0].mean()), 2)); out["mean_loss"] = float(v[v < 0].mean())
    # buy or build: rupees per ticket against rupees per month
    out["cross"] = {t: (9e6 - 1.2e6) / 12 / (6 - t) * 12 for t in (1.0,)}; print("buy at 6 rupees a ticket and 12 lakh a year, or run your own at 1 rupee and 90 lakh a year: equal at", f"{out['cross'][1.0]:,.0f} tickets a year")
    json.dump(out, open("roi_uncertainty.json", "w"), indent=1)
