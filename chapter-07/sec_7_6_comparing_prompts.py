"""Section 7.6: the arithmetic of comparing prompts honestly. Standard library and NumPy only."""
import math
import numpy as np

fixed, broke = 12, 2                                                   # Solved Example 7.7
n = fixed + broke
print(f"paired test: p = {2 * sum(math.comb(n, k) for k in range(broke + 1)) / 2 ** n:.3f}")

def kappa(both_good, judge_only, human_only, both_bad):                # Solved Example 7.6
    n = both_good + judge_only + human_only + both_bad
    po = (both_good + both_bad) / n
    j, h = (both_good + judge_only) / n, (both_good + human_only) / n
    pe = j * h + (1 - j) * (1 - h)
    return po, pe, (po - pe) / (1 - pe)
print("agreement %.2f, by chance %.3f, kappa %.3f" % kappa(28, 7, 3, 12))

def users_per_arm(p, delta): return 16 * p * (1 - p) / delta ** 2      # Solved Example 7.8
for d in (0.10, 0.05, 0.02, 0.01): print(f"baseline 80%, detect {d:.0%}: {users_per_arm(0.8, d):,.0f} per version")

# The winner's curse: try many prompts, keep the best score
rng = np.random.default_rng(0)
print("\ncandidates  dev size   score of winner   its true accuracy")
for dev in (50, 200, 1000):
    for m in (1, 5, 20, 100):
        true = np.clip(rng.normal(0.80, 0.02, (20000, m)), 0, 1)       # real differences are small
        score = rng.binomial(dev, true) / dev
        best = score.argmax(1)
        rows = np.arange(20000)
        print(f"{m:6d} {dev:10d} {score[rows, best].mean():14.1%} {true[rows, best].mean():18.1%}")
