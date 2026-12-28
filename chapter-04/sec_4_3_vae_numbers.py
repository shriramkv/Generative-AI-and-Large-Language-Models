# Section 4.3: the KL term and the reparameterisation trick, with numbers you can check by hand
import math
import torch

kl = lambda mu, s: -0.5 * (1 + math.log(s ** 2) - mu ** 2 - s ** 2)
print("Solved Example 4.2: KL(N(1, 0.5^2) || N(0, 1)) =", round(kl(1, 0.5), 4))
torch.manual_seed(0)
z = 1 + 0.5 * torch.randn(1_000_000)
q, p = torch.distributions.Normal(1., 0.5), torch.distributions.Normal(0., 1.)
print("by simulation:", round((q.log_prob(z) - p.log_prob(z)).mean().item(), 4))
for mu, s in ((0, 1), (0, 0.1), (2, 1)):
    print(f"mu {mu} sigma {s}: KL {kl(mu, s):.4f}")

# Solved Example 4.3: gradient of z^2 through a random sample
mu, sigma, eps = torch.tensor(1.0, requires_grad=True), torch.tensor(0.5, requires_grad=True), torch.tensor(0.8)
z = mu + sigma * eps
(z ** 2).backward()
print("z =", z.item(), " dL/dmu =", mu.grad.item(), " dL/dsigma =", sigma.grad.item())
