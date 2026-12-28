# Section 2.1: the Python and NumPy patterns used throughout the book
import numpy as np

# 1. A function with a default argument and a docstring
def normalise(x, eps=1e-8):
    """Shift x to mean 0 and scale it to standard deviation 1."""
    return (x - x.mean()) / (x.std() + eps)

vibration = np.array([2.1, 2.4, 1.9, 2.2, 6.8])     # mm/s, five readings
print(np.round(normalise(vibration), 2))            # [-0.52 -0.36 -0.63 -0.47  1.99]

# 2. Selecting data without a loop
print(vibration[vibration > 5])                     # [6.8]
print(vibration[-2:])                               # [2.2 6.8]

# 3. Working along an axis: 3 machines, 4 readings each
readings = np.arange(12).reshape(3, 4)
print(readings.mean(axis=1))                        # per machine: [1.5 5.5 9.5]
print(readings.mean(axis=0))                        # per time step: [4. 5. 6. 7.]

# 4. A seeded generator makes an experiment repeatable
rng = np.random.default_rng(42)
print(np.round(rng.normal(size=3), 3))              # [ 0.305 -1.04   0.75 ]
