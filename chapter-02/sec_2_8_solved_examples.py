# Section 2.8: every number in the solved examples, computed
import numpy as np
np.set_printoptions(precision=4, suppress=True)
sig = lambda z: 1 / (1 + np.exp(-z))

print("Bayes: ", 0.95 * 0.02 + 0.10 * 0.98, 0.95 * 0.02 / (0.95 * 0.02 + 0.10 * 0.98))
p = np.array([.5, .25, .125, .125]); q = np.array([.25] * 4)
print("H(p), H(p,q), KL:", -(p*np.log2(p)).sum(), -(p*np.log2(q)).sum(), (p*np.log2(p/q)).sum())

print("Perceptron on OR")
w, b = np.zeros(2), 0.0
D = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1)]
for epoch in range(1, 6):
    err = 0
    for x, t in D:
        x = np.array(x); y = int(w @ x + b > 0); e = t - y
        if e: w, b, err = w + e * x, b + e, err + 1
        print("  epoch", epoch, x, "target", t, "output", y, "w", w, "b", b)
    if not err: break

print("Two-layer network")
x = np.array([1.0, 0.5]); y = 1.0; lr = 0.5
W1 = np.array([[0.2, 0.4], [-0.3, 0.6]]); b1 = np.array([0.1, 0.0]); w2 = np.array([0.5, -0.4]); b2 = 0.2
def fwd():
    z1 = W1 @ x + b1; h = sig(z1); z2 = w2 @ h + b2; p = sig(z2); return z1, h, z2, p, -np.log(p)
z1, h, z2, p, L = fwd(); print(" z1", z1, "h", h, "z2", round(z2, 4), "p", round(p, 4), "L", round(L, 4))
d2 = p - y; gw2 = d2 * h; d1 = d2 * w2 * h * (1 - h); gW1 = np.outer(d1, x)
print(" d2", round(d2, 4), "dw2", gw2, "db2", round(d2, 4), "\n h(1-h)", h*(1-h), "d1", d1, "\n dW1", gW1.ravel(), "db1", d1)
W1 = W1 - lr * gW1; b1 = b1 - lr * d1; w2 = w2 - lr * gw2; b2 = b2 - lr * d2
print(" new W1", W1.ravel(), "b1", b1, "w2", w2, "b2", round(b2, 4)); _, h, z2, p, L = fwd(); print(" new p", round(p, 4), "L", round(L, 4))

print("Convolution")
I = np.array([[0,0,9,9],[0,0,9,9],[0,0,9,9],[0,0,9,9]]); K = np.array([[-1,0,1]]*3)
print(np.array([[(I[r:r+3, c:c+3] * K).sum() for c in range(2)] for r in range(2)]))
I5 = np.array([[0,0,0,9,9]]*5); print(np.array([[(I5[r:r+3, c:c+3] * K).sum() for c in range(3)] for r in range(3)]))
