"""Section 17.5: a yield model that looks excellent and fails in the next season. Invented villages and seasons.    Needs numpy, scikit-learn; about a minute."""
import json, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
r = np.random.default_rng(3); V, Y, F = 60, 8, 12                                   # villages, seasons, fields in each village
soil = r.normal(0, .45, V); lat, lon = r.uniform(8, 13, V), r.uniform(76, 80, V); rain_y = r.normal(0, 1, Y); rows = []
for v in range(V):
    for y in range(Y):
        rain = .8 * rain_y[y] + .4 * r.normal(); shock = r.normal(0, .35)               # shock: pests and local weather of this village in this season; the model cannot see it
        for f in range(F):
            fert = r.normal(0, 1); green = .45 * rain + .3 * soil[v] + .25 * fert + r.normal(0, .35)
            rows.append((v, y, lat[v], lon[v], 80 + 25 * rain + r.normal(0, 1), .55 + .08 * green + r.normal(0, .01), fert, 4 + .45 * rain - .18 * rain ** 2 + soil[v] + .2 * fert + shock + r.normal(0, .25)))
D = np.array(rows); vil, sea, X, t = D[:, 0], D[:, 1], D[:, 2:7], D[:, 7]; out = {}
def test(split, groups=None):
    p = np.zeros(len(t))
    for a, b in split.split(X, t, groups): p[b] = RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=2).fit(X[a], t[a]).predict(X[b])
    return dict(r2=float(r2_score(t, p)), error=float(mean_absolute_error(t, p)))
out["fields mixed at random"] = test(KFold(8, shuffle=True, random_state=0)); out["villages never seen"] = test(GroupKFold(8), vil); out["seasons never seen"] = test(GroupKFold(8), sea)
b = np.zeros(len(t))
for y in range(Y):
    for v in range(V): b[(vil == v) & (sea == y)] = t[(vil == v) & (sea != y)].mean()
out["simple rule: the village's average of other seasons"] = dict(r2=float(r2_score(t, b)), error=float(mean_absolute_error(t, b)))
for k, v in out.items(): print(f"{k:55s} R2 {v['r2']:+.2f}   average error {v['error']:.2f} tonnes per hectare")
json.dump(out, open("crop_yield.json", "w"), indent=1)
