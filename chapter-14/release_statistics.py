"""Sections 14.5 to 14.7: how often do our alarms and gates decide wrongly? Standard library only; about a minute."""
import json, random
r = random.Random(0); out = {}
def runs(n, old, new, shift=0.12):
    """n test questions answered by both versions. They mostly agree; where they differ, one gains or loses."""
    gain = max(0, new - old) + shift / 2; lose = max(0, old - new) + shift / 2; a = b = 0
    for _ in range(n): u = r.random(); a += u < gain; b += gain <= u < gain + lose
    return a, b                                                       # fixed by the new version, broken by it
def p_worse(a, b):
    """Probability of at least b losses among a + b changes, if gains and losses were equally likely (one-sided sign test)."""
    from math import comb
    n = a + b; return sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n if n else 1.0
print("Gate on n questions, old version 85% right"); T = 4000
for n in (100, 200, 500, 1000):
    row = {}
    for name, new in (("equal", .85), ("3 points worse", .82), ("6 points worse", .79)):
        d = [runs(n, .85, new) for _ in range(T)]; row[name] = [sum(b > a for a, b in d) / T, sum(b - a > .02 * n for a, b in d) / T, sum(p_worse(a, b) < .05 for a, b in d) / T]
    out[f"gate{n}"] = row; print(f"  n = {n:4d}  blocked: ", "   ".join(f"{k}: any drop {v[0]:.0%}, drop over 2 points {v[1]:.0%}, sign test {v[2]:.0%}" for k, v in row.items()))
print("Sentinel: 20 prompts an hour, normally 95% right; the model changes and only 80% are right")
def first_alarm(p, rule, hours=5000):
    h = []
    for t in range(1, hours + 1):
        h.append(sum(r.random() < p for _ in range(20)))
        if rule(h): return t
    return hours
rules = {"below 18 of 20 once": lambda h: h[-1] < 18, "below 18 twice running": lambda h: len(h) > 1 and h[-1] < 18 and h[-2] < 18, "below 16 of 20 once": lambda h: h[-1] < 16, "below 68 of the last 80 runs": lambda h: len(h) > 3 and sum(h[-4:]) < 69}
for k, f in rules.items(): ok = sum(first_alarm(.95, f) for _ in range(300)) / 300; bad = sum(first_alarm(.80, f) for _ in range(2000)) / 2000; out[k] = [ok, bad]; print(f"  alarm when {k:30s} false alarm every {ok / 24:6.1f} days   real change noticed after {bad:.1f} hours")
json.dump(out, open("release_statistics.json", "w"))
