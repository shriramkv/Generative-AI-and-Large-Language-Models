"""Section 19.2: what more attempts really buy. Three honest corrections to the textbook curve: attempts are not independent, some questions are hopeless, and a checker is not perfect.
Exact arithmetic where possible, simulation where not. Needs numpy; seconds.     python voting_reality.py"""
import json
from math import comb
import numpy as np
def majority(p, n):
    """Exact probability that the majority of n independent attempts is right."""
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) * (1 if 2 * k > n else .5 if 2 * k == n else 0) for k in range(n + 1))
def mixture(p, n, hard, p_hard=.05):
    """A share `hard` of the questions is almost hopeless for the model, the rest easier, so that the average is p."""
    p_easy = min(1., (p - hard * p_hard) / (1 - hard)); return (1 - hard) * majority(p_easy, n) + hard * majority(p_hard, n), p_easy
def correlated(p, n, rho, trials=40000, seed=0):
    """Attempts share a hidden difficulty: the model tends to make the same mistake again. rho is the correlation between two attempts."""
    r = np.random.default_rng(seed); a = max(1e-6, p * (1 / rho - 1)); b = max(1e-6, (1 - p) * (1 / rho - 1))                 # beta-binomial
    q = r.beta(a, b, trials); k = r.binomial(n, q[:, None].repeat(1, 1).ravel()).reshape(-1); return float(np.mean(np.where(2 * k > n, 1., np.where(2 * k == n, .5, 0.))))
def best_of_n(p, n, right_ok=.95, wrong_ok=.10):
    """A checker keeps the first answer it accepts. right_ok: a right answer is accepted. wrong_ok: a wrong one is accepted by mistake."""
    acc = p * right_ok + (1 - p) * wrong_ok; good = p * right_ok
    return (good / acc) * (1 - (1 - acc) ** n) + p * (1 - acc) ** n                                                            # if nothing is accepted, the first answer is used
if __name__ == "__main__":
    N = [1, 3, 5, 11, 21, 31]; out = {"N": N}
    print("per-sample accuracy p = 0.65\n"); out["independent"] = [majority(.65, n) for n in N]; print("textbook, independent attempts :", [f"{v:.3f}" for v in out["independent"]])
    for rho in (.2, .4, .6): out[f"correlated {rho}"] = [correlated(.65, n, rho) for n in N]; print(f"attempts correlated by {rho}       :", [f"{v:.3f}" for v in out[f'correlated {rho}']])
    for hard in (.2, .35): v = [mixture(.65, n, hard) for n in N]; out[f"hard share {hard}"] = [x[0] for x in v]; print(f"{hard:.0%} of questions almost hopeless :", [f"{x[0]:.3f}" for x in v], f"(the rest at p = {v[0][1]:.2f})")
    print("\na checker that keeps the first accepted answer (p = 0.65)")
    for a, b in ((1., 0.), (.95, .10), (.90, .30)): out[f"checker {a} {b}"] = [best_of_n(.65, n, a, b) for n in N]; print(f"  right accepted {a:.0%}, wrong accepted {b:.0%}:", [f"{v:.3f}" for v in out[f'checker {a} {b}']])
    print("\ncost of one right answer, in attempts (independent, p = 0.65):", {n: round(n / majority(.65, n), 2) for n in N}); out["cost"] = {str(n): n / majority(.65, n) for n in N}
    out["break even"] = {str(n): (majority(.65, n) - majority(.65, 1)) for n in N}; json.dump(out, open("voting_reality.json", "w"), indent=1)
