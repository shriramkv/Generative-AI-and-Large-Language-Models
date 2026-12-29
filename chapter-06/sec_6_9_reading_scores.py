"""Section 6.9: how much do two scores really differ?"""
import math, random
print("Elo win probability:", {d: round(1 / (1 + 10 ** (-d / 400)), 3) for d in (0, 20, 50, 100, 200, 400)})
for n in (50, 150, 500, 1000, 5000):
    print(f"n = {n:5d}: 72% +/- {1.96 * math.sqrt(0.72 * 0.28 / n):.1%}")
# Karthik's 150 questions, both models answering all of them (paired): A only 9, B only 24
a_only, b_only, n = 9, 24, 150
z = (b_only - a_only) / math.sqrt(a_only + b_only)
p = sum(math.comb(33, k) for k in range(b_only, 34)) / 2 ** 33 * 2
print(f"paired: {n} questions, A only {a_only}, B only {b_only}, gap {(b_only - a_only) / n:.0%}, z = {z:.2f}, exact p = {p:.3f}")
