# Section 5.1: measure how the cost of self-attention grows with sequence length
import time
import torch

torch.set_num_threads(1)
D = 64
previous = None
print("tokens   score matrix entries   memory   time per pass   growth")
for n in (1000, 2000, 4000, 8000, 16000):
    q, k, v = (torch.randn(n, D) for _ in range(3))
    best = 9e9
    for _ in range(3):
        t = time.time()
        torch.softmax(q @ k.T / D ** 0.5, -1) @ v
        best = min(best, time.time() - t)
    growth = f"{best / previous:.1f}x" if previous else "-"
    print(f"{n:6,} {n * n:18,} {n * n * 4 / 1e6:10,.0f} MB {best * 1000:10.0f} ms {growth:>10}")
    previous = best
