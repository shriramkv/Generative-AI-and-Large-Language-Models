"""Section 12.7: two agents with the same average score and very different reliability; and how to estimate pass^k. Seconds."""
import math, random
def pass_k(successes, n, k): return math.comb(successes, k) / math.comb(n, k)          # chance that k different runs, drawn from the n, all passed
r = random.Random(0); TASKS, RUNS = 200, 10
steady = [0.98 if t < 163 else 0.02 for t in range(TASKS)]                              # nearly always right, or nearly always wrong
moody = [0.80] * TASKS                                                                  # each task is a gamble
for name, ps in (("agent A", steady), ("agent B", moody)):
    c = [sum(r.random() < p for _ in range(RUNS)) for p in ps]; print(name, f"average {sum(c) / TASKS / RUNS:.0%}", "  ".join(f"pass^{k} {sum(pass_k(x, RUNS, k) for x in c) / TASKS:.0%}" for k in (1, 3, 5, 8)))
print("one task, 8 of 10 runs passed: pass^3 estimate", f"{pass_k(8, 10, 3):.3f}", " naive (0.8)^3", 0.8 ** 3)
