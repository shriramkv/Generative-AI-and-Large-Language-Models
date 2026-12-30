"""Section 16.1: three definitions of fairness on simulated loans, and why leaving out the group does not remove a bias.
All applicants, groups and rates are invented.  Needs numpy; seconds.    python loan_fairness.py"""
import json, numpy as np
r = np.random.default_rng(0); N = 200_000
def sigmoid(z): return 1 / (1 + np.exp(-z))
def report(name, yes, good, g):
    out = {}
    for k, label in ((0, "A"), (1, "B")):
        m = g == k; out[label] = dict(approved=yes[m].mean(), good_approved=yes[m & good].mean(), bad_approved=yes[m & ~good].mean(), repaid=good[m & yes].mean())
    out["profit"] = float(np.where(yes, np.where(good, 1.0, -4.0), 0).sum() / N * 1000)           # a repaid loan earns 1, a failed one costs 4 (per 1,000 applicants)
    print(f"{name:34s}" + "  ".join(f"{l}: approved {v['approved']:.0%}, of the good {v['good_approved']:.0%}, of the bad {v['bad_approved']:.0%}, repaid {v['repaid']:.0%} |" for l, v in out.items() if l != "profit") + f" profit {out['profit']:.0f}"); return out
# ---- 1. a perfectly calibrated score, two groups with different shares of applicants who will repay
g = (r.random(N) < .4).astype(int); z = r.normal(np.where(g == 0, 1.6, 0.8), 1.3); p = sigmoid(z); good = r.random(N) < p
res = {"base": [float(good[g == k].mean()) for k in (0, 1)]}; print("share of applicants who would repay: A %.0f%%, B %.0f%%" % tuple(100 * x for x in res["base"]))
for lo in (.5, .8): print("  among scores near", lo, "repaid:", [f"{good[(g == k) & (abs(p - lo) < .02)].mean():.0%}" for k in (0, 1)])
res["one threshold"] = report("same threshold for both", p >= .8, good, g); share = (p >= .8).mean()
t = [np.quantile(p[g == k], 1 - share) for k in (0, 1)]; res["equal approval"] = report("equal share approved", p >= np.where(g == 0, *t), good, g)
tpr = (p >= .8)[good].mean(); t = [np.quantile(p[(g == k) & good], 1 - tpr) for k in (0, 1)]; res["equal opportunity"] = report("equal share of the good approved", p >= np.where(g == 0, *t), good, g)
res["thresholds"] = [float(x) for x in t]; print("  thresholds for equal opportunity:", [f"{x:.2f}" for x in t])
# ---- 2. past decisions were unfair to group B; the model learns them. Does it help to hide the group?
g = (r.random(N) < .4).astype(int); income = r.normal(0, 1, N); area = (r.random(N) < np.where(g == 1, .85, .15)).astype(float)        # the postal area says a lot about the group
truly = income + r.normal(0, .8, N) > 0; past = income - .8 * g + r.normal(0, .8, N) > 0                                             # equal ability, but officers marked B down
def fit(X, y, steps=400):
    X = np.column_stack([np.ones(N), *X]); w = np.zeros(X.shape[1])
    for _ in range(steps): q = sigmoid(X @ w); w -= np.linalg.solve((X * (q * (1 - q))[:, None]).T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ (q - y)) if _ < 12 else 0
    return X @ w
res["proxy"] = {}
for name, X in (("group known", [income, area, g]), ("group hidden, area kept", [income, area]), ("group and area hidden", [income])):
    yes = fit(X, past.astype(float)) > 0; gap = [float(yes[(g == k) & truly].mean()) for k in (0, 1)]; res["proxy"][name] = gap; print(f"{name:26s} capable applicants approved: A {gap[0]:.0%}, B {gap[1]:.0%}")
print("past officers              capable applicants approved:", [f"{past[(g == k) & truly].mean():.0%}" for k in (0, 1)]); res["proxy"]["past"] = [float(past[(g == k) & truly].mean()) for k in (0, 1)]
json.dump(res, open("loan_fairness.json", "w"), indent=1, default=float)
