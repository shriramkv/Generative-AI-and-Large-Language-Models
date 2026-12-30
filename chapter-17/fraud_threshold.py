"""Section 17.3: where should a bank set the alarm for suspicious payments? Invented payments, one in 500 fraudulent.   Needs numpy, scikit-learn; under a minute."""
import json, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
r = np.random.default_rng(0)
def payments(n, new_trick=0.):
    y = r.random(n) < .002; amount = np.exp(r.normal(np.where(y, 9.4, 7.3), 1.1)); night = r.random(n) < np.where(y, .45, .08); new_payee = r.random(n) < np.where(y, .85, .18); age = np.exp(r.normal(np.where(y, 4.2, 6.6), 1.2)); speed = r.poisson(np.where(y, 3.0, .7))
    t = y & (r.random(n) < new_trick); amount[t] = np.exp(r.normal(7.3, 1.1, t.sum())); night[t] = r.random(t.sum()) < .08; age[t] = np.exp(r.normal(6.6, 1.2, t.sum())); speed[t] = r.poisson(.7, t.sum())      # fraud that imitates normal customers
    return np.column_stack([amount, night, new_payee, age, speed]).astype(float), y, amount
X, y, _ = payments(400_000); m = HistGradientBoostingClassifier(random_state=0, max_iter=80, learning_rate=.05, min_samples_leaf=200).fit(X, y); out = {}
def costs(p, y, a, t, call=150): f = p >= t; return dict(alerts=int(f.sum()), found=float(f[y].mean()), right=float(y[f].mean()) if f.any() else 0., cost=float((a[y & ~f]).sum() + f.sum() * call) / 1e5)
for name, tr in (("same fraud as in training", 0.), ("half of the fraud imitates normal customers", .5)):
    X2, y2, a2 = payments(500_000, tr); p = m.predict_proba(X2)[:, 1]; print(f"\n{name}: {len(y2):,} payments, {y2.sum()} frauds worth {a2[y2].sum() / 1e5:.0f} lakh"); rows = {}
    grid = np.unique(np.quantile(p, 1 - np.array([.0002, .0005, .001, .002, .003, .005, .01, .02, .05, .1, .2])))
    for k in (.0005, .001, .002, .005, .01, .05): t = np.quantile(p, 1 - k); rows[k] = costs(p, y2, a2, t); print(f"  alarm for the top {k:.2%}: ", {a: round(b, 3) for a, b in rows[k].items()})
    money = p * X2[:, 0]; f = money >= 150; rows["expected loss above the price of a call"] = dict(alerts=int(f.sum()), found=float(f[y2].mean()), right=float(y2[f].mean()), cost=float(a2[y2 & ~f].sum() + f.sum() * 150) / 1e5); print("  call when p x amount > 150 rupees:", {a: round(b, 3) for a, b in list(rows.values())[-1].items()}); out[name] = dict(frauds=int(y2.sum()), worth=float(a2[y2].sum() / 1e5), accuracy_of_doing_nothing=float(1 - y2.mean()), rows={str(k): v for k, v in rows.items()})
json.dump(out, open("fraud_threshold.json", "w"), indent=1)
