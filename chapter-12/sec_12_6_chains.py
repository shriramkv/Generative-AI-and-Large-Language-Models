"""Section 12.6: errors multiply along a chain of agents, and an independent check breaks the chain. Seconds."""
import random
def exact(p, n, d=0.0, retries=0):
    """Chance that n steps are all right, when each is right with probability p, a checker notices a fault with probability d and the step is then repeated."""
    ok = p; bad = 1 - p
    q = p * sum((bad * d) ** r for r in range(retries + 1)); return q ** n
def simulate(p, n, d, retries, runs=100_000, r=random.Random(0)):
    good = 0
    for _ in range(runs):
        for _ in range(n):
            for t in range(retries + 1):
                right = r.random() < p
                if right or r.random() > d or t == retries: break
            if not right: break
        else: good += 1
    return good / runs
for n in (1, 3, 5, 10, 20): print(f"{n:2d} steps at 95%: no checks {exact(.95, n):.0%}   with a checker that notices 80% of faults and allows 2 retries {exact(.95, n, .8, 2):.0%} (simulated {simulate(.95, n, .8, 2):.0%})")
