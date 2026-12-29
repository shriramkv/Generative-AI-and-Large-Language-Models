# Solved Examples 5.2 to 5.8: every number can be checked by hand
import math
import numpy as np
np.set_printoptions(precision=4, suppress=True)

# 5.2 Multi-head attention: shapes and parameters
d, h = 512, 8
print("5.2 head size", d // h, " parameters", 4 * d * d, " (with biases", 4 * d * d + 4 * d, ")")

# 5.3 Sinusoidal encoding for d = 4
pe = lambda pos, d=4: np.array([f(pos / 10000 ** (2 * i / d)) for i in range(d // 2) for f in (np.sin, np.cos)])
for pos in (0, 1, 2):
    print("5.3 position", pos, pe(pos))
print("    dot products: PE(1).PE(2) =", round(pe(1) @ pe(2), 4), " PE(11).PE(12) =", round(pe(11) @ pe(12), 4))

# 5.4 Rotary embedding in two dimensions, 30 degrees per position
rot = lambda deg: np.array([[math.cos(math.radians(deg)), -math.sin(math.radians(deg))], [math.sin(math.radians(deg)), math.cos(math.radians(deg))]])
q, k = np.array([1.0, 0.0]), np.array([1.0, 1.0])
print("5.4 unrotated score", q @ k)
for pq, pk in ((3, 1), (10, 8), (3, 2)):
    print(f"    query at {pq}, key at {pk}:", rot(30 * pq) @ q, rot(30 * pk) @ k, " score", round((rot(30 * pq) @ q) @ (rot(30 * pk) @ k), 4))

# 5.5 ALiBi with slope 0.5
scores = np.array([2.0, 1.0, 1.0, 1.5]); distance = np.array([3, 2, 1, 0])
soft = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
print("5.5 without bias", soft(scores), " biased scores", scores - 0.5 * distance, " with bias", soft(scores - 0.5 * distance))

# 5.6 LayerNorm and RMSNorm
x = np.array([2.0, 4.0, 6.0, 8.0])
print("5.6 mean", x.mean(), " variance", x.var(), " LayerNorm", (x - x.mean()) / x.std(), " rms", np.sqrt((x ** 2).mean()), " RMSNorm", x / np.sqrt((x ** 2).mean()))

# 5.7 KV cache: 80 layers, 64 query heads of size 128, 16-bit numbers, 8,192 tokens
for name, kv in (("multi-head", 64), ("grouped, 8 groups", 8), ("multi-query", 1)):
    per_token = 2 * 80 * kv * 128 * 2
    print(f"5.7 {name:18s} {per_token / 1e6:.3f} MB per token   {per_token * 8192 / 1e9:.2f} GB for 8,192 tokens")

# 5.8 Mixture of experts: route one token to the best 2 of 4 experts
g = np.array([2.0, 0.5, 1.0, -1.0]); top = np.argsort(-g)[:2]
w = soft(g[top]); out = np.array([[1.0, 0.0], [5.0, 5.0], [0.0, 2.0], [9.0, 9.0]])
print("5.8 chosen experts", top + 1, " weights", w, " output", w @ out[top])
print("    FFN parameters, d = 512: one dense", 8 * 512 ** 2, " 8 experts", 8 * 8 * 512 ** 2, " used per token (top 2)", 2 * 8 * 512 ** 2)
