# Section 3.5: one Word2Vec update by hand, GloVe's weighting, and FastText's subwords
import numpy as np
np.set_printoptions(precision=4, suppress=True)
sig = lambda x: 1 / (1 + np.exp(-x))

# Solved Example 3.5: skip-gram with one positive and one negative example
v = np.array([0.5, 0.2])                  # centre word "pump"
u_pos = np.array([0.4, -0.1])             # context word "leaking" (true neighbour)
u_neg = np.array([0.3, 0.6])              # context word "holiday" (random negative)
eta = 0.5
def loss():
    return -np.log(sig(u_pos @ v)) - np.log(sig(-u_neg @ v))
print("scores", u_pos @ v, u_neg @ v, " probabilities", sig(u_pos @ v), sig(u_neg @ v), " loss", loss())
e_pos, e_neg = sig(u_pos @ v) - 1, sig(u_neg @ v) - 0        # prediction minus label
g_v, g_pos, g_neg = e_pos * u_pos + e_neg * u_neg, e_pos * v, e_neg * v
print("errors", e_pos, e_neg, " gradients", g_v, g_pos, g_neg)
v, u_pos, u_neg = v - eta * g_v, u_pos - eta * g_pos, u_neg - eta * g_neg
print("new vectors", v, u_pos, u_neg, " probabilities", sig(u_pos @ v), sig(u_neg @ v), " loss", loss())

# GloVe weighting function
f = lambda x, x_max=100, a=0.75: min(1.0, (x / x_max) ** a)
print("GloVe weights for counts 1, 10, 100, 1000:", [round(f(x), 3) for x in (1, 10, 100, 1000)])

# FastText: a word is the sum of its character n-grams
def subwords(word, n=3):
    w = f"<{word}>"
    return {w[i:i + n] for i in range(len(w) - n + 1)}
print(sorted(subwords("pumping")))
for a, b in (("pumping", "pumps"), ("pumping", "holiday"), ("leakage", "leaking")):
    A, B = subwords(a), subwords(b)
    print(f"{a} / {b}: {len(A & B)} shared of {len(A | B)}")
