# Section 4.4: an inverse autoregressive flow by hand, then bending a Gaussian into a banana
import math
import torch
from torch import nn

# --- Solved Example 4.4
e = torch.tensor([0.5, -1.0])
mu1, s1 = 1.0, 2.0                                           # the first pair depends on nothing
z1 = mu1 + s1 * e[0]
mu2, s2 = 0.5 * e[0], math.exp(0.4 * e[0])                   # the second pair looks at e1 only
z2 = mu2 + s2 * e[1]
base = -0.5 * (e ** 2).sum() - math.log(2 * math.pi)
print(f"z = ({z1:.4f}, {z2:.4f})  sigma2 {s2:.4f}  log det {math.log(s1) + math.log(s2):.4f}  "
      f"log q(e) {base:.4f}  log q(z) {base - math.log(s1) - math.log(s2):.4f}")

# --- The target posterior: a curved, banana-shaped density in two dimensions
def log_p(z):
    return -0.5 * (z[:, 0] / 1.5) ** 2 - 0.5 * ((z[:, 1] - 0.6 * z[:, 0] ** 2 + 1.5) / 0.4) ** 2 - math.log(2 * math.pi * 1.5 * 0.4)

class Step(nn.Module):
    """One IAF step: each new value is shifted and scaled by a function of the EARLIER inputs only."""
    def __init__(self):
        super().__init__()
        self.first = nn.Parameter(torch.zeros(2))
        self.net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 2))
    def forward(self, e):
        m, s = self.net(e[:, :1]).chunk(2, -1)
        s = torch.tanh(s) * 2
        z = torch.cat([self.first[0] + self.first[1].exp() * e[:, :1], m + s.exp() * e[:, 1:]], 1)
        return z, self.first[1] + s[:, 0]                    # new point, log determinant

def fit(steps):
    torch.manual_seed(0)
    loc, scale = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))
    flow = nn.ModuleList(Step() for _ in range(steps))
    opt = torch.optim.Adam([loc, scale, *flow.parameters()], 5e-3)
    def sample(n):
        e = torch.randn(n, 2)
        logq = -0.5 * (e ** 2).sum(1) - math.log(2 * math.pi) - scale.sum()
        z = loc + scale.exp() * e
        for k, f in enumerate(flow):
            z, ld = f(z); logq = logq - ld
            if k < steps - 1:
                z = z.flip(1)                                # let the other coordinate go first next time
        return z, logq
    for _ in range(4000):
        z, logq = sample(256)
        loss = (logq - log_p(z)).mean()                      # KL(q || p)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        z, logq = sample(100_000)
        return (logq - log_p(z)).mean().item(), z[:600]

out = {}
for steps in (0, 1, 3):
    kl, z = fit(steps); out[steps] = z
    print(f"{steps} flow steps: KL to the true posterior {kl:.3f}")
torch.manual_seed(1)
e = torch.randn(600, 2); x = 1.5 * e[:, 0]
out["true"] = torch.stack([x, 0.6 * x ** 2 - 1.5 + 0.4 * e[:, 1]], 1)
torch.save(out, "iaf_samples.pt")
