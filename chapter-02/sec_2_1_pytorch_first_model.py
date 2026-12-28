# Section 2.1: the five-part PyTorch training pattern, on a problem with a known answer
import torch
from torch import nn

torch.manual_seed(0)

# 1. Data: y = 3x + 2 plus a little noise
x = torch.linspace(-1, 1, 100).unsqueeze(1)         # shape (100, 1)
y = 3 * x + 2 + 0.1 * torch.randn_like(x)

# 2. Model, 3. loss function, 4. optimiser
model = nn.Linear(1, 1)                             # one weight, one bias
loss_fn = nn.MSELoss()
optimiser = torch.optim.SGD(model.parameters(), lr=0.1)

# 5. Training loop
for step in range(201):
    loss = loss_fn(model(x), y)                     # forward pass
    optimiser.zero_grad()                           # clear old gradients
    loss.backward()                                 # backward pass
    optimiser.step()                                # update the parameters
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}")

print(f"learnt: y = {model.weight.item():.2f}x + {model.bias.item():.2f}")
