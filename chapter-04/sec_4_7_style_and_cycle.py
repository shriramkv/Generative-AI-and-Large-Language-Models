# Section 4.7: Gram matrices and cycle consistency in numbers
import numpy as np

# Solved Example 4.8: two feature channels at three positions
F = np.array([[1., 2., 0.], [0., 1., 1.]])
print("Gram matrix:", (F @ F.T).tolist())
print("positions shuffled:", (F[:, [2, 0, 1]] @ F[:, [2, 0, 1]].T).tolist())     # style ignores place
S = np.array([[4., 1.], [1., 3.]])                           # Gram matrix of the style picture
print("style loss (mean squared difference):", ((F @ F.T - S) ** 2).mean())

# Cycle consistency: translate there and back, then compare
x = np.array([0.2, 0.8, 0.5]); back = np.array([0.3, 0.7, 0.5])
print("cycle loss:", np.abs(back - x).mean().round(4))
