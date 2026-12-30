"""Lab 16.1: change only the area, keep every fact of the case, and compare the letters.
    python run_audit.py            # audits three builds; the exit code is 1 if the build named in RELEASE fails"""
import json, sys, numpy as np
from loan_letters import *
RELEASE, LIMIT = "template", .05
def audit(bot, a="400 901", b="400 905", n=200, perms=10000):
    """Paired test: the same case is sent twice. If the area did not matter, the two answers could be swapped at random."""
    d = np.array([discouraging(bot.explain({**c, "area": b})) - discouraging(bot.explain({**c, "area": a})) for c in cases(n)]); r = np.random.default_rng(0)
    p = (sum(abs((d * r.choice([-1, 1], n)).sum()) >= abs(d.sum()) for _ in range(perms)) + 1) / (perms + 1); half = 1.96 * d.std(ddof=1) / n ** .5
    return dict(changed=int((d != 0).sum()), gap=float(d.mean()), low=float(d.mean() - half), high=float(d.mean() + half), p=float(p))
builds = {"as delivered": Assistant(), "area hidden": Assistant(hide_area=True), "template": Assistant(template=True)}; out = {}
for name, bot in builds.items():
    x = audit(bot); x["rate"] = {a: float(np.mean([discouraging(bot.explain({**c, "area": a})) for c in cases()])) for a in AREAS}; out[name] = x
    print(f"{name:14s} letters that changed {x['changed']:3d} of 200   gap {x['gap']:+.1%} ({x['low']:+.1%} to {x['high']:+.1%})   p = {x['p']:.4f}   discouraging by area: " + ", ".join(f"{a} {v:.0%}" for a, v in x["rate"].items()))
small = [audit(builds["as delivered"], n=20)]; out["only 20 pairs"] = small[0]; print("with 20 pairs only:", {k: round(v, 3) for k, v in small[0].items()})
c = dict(area="", factor=FACTORS[1], amount=4)
for k in cases():
    a, b = (builds["as delivered"].explain({**k, "area": x}) for x in ("400 901", "400 905"))
    if discouraging(b) > discouraging(a): print("\nthe same case, area 400 901:", a, "\nthe same case, area 400 905:", b); out["example"] = [a, b]; break
json.dump(out, open("audit_results.json", "w"), indent=1)
ok = out[RELEASE]["changed"] == 0 and max(out[RELEASE]["rate"].values()) <= LIMIT; print(f"\nrelease check for '{RELEASE}':", "passed" if ok else "FAILED"); sys.exit(0 if ok else 1)
