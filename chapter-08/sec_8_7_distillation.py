"""Section 8.7: distillation on scikit-learn's handwritten digits. A small student learns from 100 labelled images,
with and without help from a larger teacher. Averages over 20 random splits; about 2 minutes."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits

torch.set_num_threads(2)
X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)

def net(h): return nn.Sequential(nn.Linear(64, h), nn.ReLU(), nn.Linear(h, 10))
def fit(model, loss_fn, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad(); loss_fn(model).backward(); opt.step()
    return model
def accuracy(m, X, y): return (m(X).argmax(1) == y).float().mean().item()

T = 4.0
def soften(logits): return F.softmax(logits / T, -1)
def soft_loss(student_logits, teacher_logits):
    return T * T * F.kl_div(F.log_softmax(student_logits / T, -1), soften(teacher_logits), reduction="batchmean")

rows = []
for seed in range(20):
    torch.manual_seed(seed)
    p = torch.randperm(len(X)); test, pool = p[:500], p[500:]
    small = pool[:100]                                                     # the only images the student has labels for
    teacher = fit(net(256), lambda m: F.cross_entropy(m(X[pool]), y[pool]), 300)
    with torch.no_grad(): tl = teacher(X)
    def student(loss): torch.manual_seed(100 + seed); return accuracy(fit(net(16), loss, 600), X[test], y[test])
    rows.append([accuracy(teacher, X[test], y[test]),
                 student(lambda m: F.cross_entropy(m(X[small]), y[small])),
                 student(lambda m: soft_loss(m(X[small]), tl[small]) + 0.1 * F.cross_entropy(m(X[small]), y[small])),
                 student(lambda m: soft_loss(m(X[pool]), tl[pool]))])
r = 100 * np.array(rows)
size = lambda h: 64 * h + h + 10 * h + 10
for name, c in zip((f"teacher, {size(256):,} parameters", f"student, {size(16):,}: 100 labels", "student: teacher's soft labels, same 100 images",
                    "student: teacher's soft labels, 1,297 images"), r.T):
    print(f"{name:52s} {c.mean():.1f}%  (+/- {c.std() / np.sqrt(20):.1f})")
print("wins of soft over hard labels on the same images:", int((r[:, 2] > r[:, 1]).sum()), "of 20")
i = next(k for k in test.tolist() if y[k] == 9 and tl[k].argmax() == 9 and tl[k].softmax(-1).max() < .98)
print("one image of a 9, teacher at T = 1:", [round(v, 3) for v in F.softmax(tl[i], -1).tolist()]); print("                      at T = 4:", [round(v, 3) for v in soften(tl[i]).tolist()])
z = torch.tensor([6.0, 3.0, 0.0])                                          # Solved Example 8.7
print("worked example T=1", F.softmax(z, -1), "T=3", F.softmax(z / 3, -1))
