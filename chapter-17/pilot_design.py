"""Sections 17.7 and 17.9: two ways to fool yourself with a pilot. Simulated people and simulated clicks.    Needs numpy; seconds."""
import json, numpy as np
r = np.random.default_rng(2); out = {}
# 1. An assistant for email saves 5% of the time. 1,000 employees; those who volunteer are keen, and they were getting faster anyway.
def office(n=1000, effect=.05):
    keen = r.normal(0, 1, n); before = np.exp(r.normal(np.log(480) - .06 * keen, .35)); trend = 1 - .03 - .03 * keen; noise = lambda: np.exp(r.normal(0, .12, n)); return keen, before * noise(), before, trend, noise, effect
def study(kind):
    keen, seen_before, base, trend, noise, eff = office(); treated = keen > .8 if kind != "lottery" else r.random(len(keen)) < .5; after = base * trend * noise() * (1 - eff * treated)
    if kind == "volunteers, before and after": return 1 - after[treated].mean() / seen_before[treated].mean()
    if kind == "volunteers against the others": return 1 - after[treated].mean() / after[~treated].mean()
    return 1 - (after[treated] / seen_before[treated]).mean() / (after[~treated] / seen_before[~treated]).mean()
for k in ("volunteers, before and after", "volunteers against the others", "lottery"): s = np.array([study(k) for _ in range(2000)]); out[k] = [float(s.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]; print(f"{k:32s} measured saving {s.mean():.1%} ({np.percentile(s, 2.5):.1%} to {np.percentile(s, 97.5):.1%})   true: 5%")
# 2. A model writes 50 versions of an advertisement. All of them are equally good: 2% of the viewers click.
first, again = [], []
for _ in range(5000): c = r.binomial(2000, .02, 50) / 2000; first.append(c.max()); again.append(r.binomial(2000, .02) / 2000)
out["ads"] = dict(true=.02, winner=float(np.mean(first)), retest=float(np.mean(again))); print(f"50 equal advertisements, 2,000 views each: the winner shows {np.mean(first):.2%}, and {np.mean(again):.2%} when it is shown again")
json.dump(out, open("pilot_design.json", "w"), indent=1)
