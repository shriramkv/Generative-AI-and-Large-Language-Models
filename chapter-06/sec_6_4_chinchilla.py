"""Section 6.4, Solved Example 6.5: the best way to split a compute budget, from the fit of Besiroglu et al. (2024)."""
import numpy as np
E, A, B, alpha, beta = 1.82, 482.0, 2085.4, 0.348, 0.366
loss = lambda N, D: E + A / N ** alpha + B / D ** beta
print("budget C   best N       best D       tokens/param   loss")
for C in (1e21, 1e22, 1e23, 1e24):
    N = (alpha * A / (beta * B) * (C / 6) ** beta) ** (1 / (alpha + beta))      # set dL/dN = 0
    D = C / (6 * N)
    grid = np.logspace(8, 13, 200001)
    assert abs(grid[loss(grid, C / 6 / grid).argmin()] / N - 1) < 1e-3          # check against brute force
    print(f"{C:.0e}   {N / 1e9:7.2f} B   {D / 1e12:6.2f} T   {D / N:8.1f}       {loss(N, D):.3f}")
C = 1e22
for N in (1e9, 4e9, 8e9, 20e9, 70e9):
    D = C / 6 / N
    print(f"N = {N / 1e9:4.0f} B, D = {D / 1e12:5.2f} T: loss {E} + {A / N ** alpha:.3f} + {B / D ** beta:.3f} = {loss(N, D):.3f}")
