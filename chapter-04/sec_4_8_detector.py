# Section 4.8: a fake detector that looks perfect, until the forger changes tools (needs Lab 4.1 first)
import numpy as np
import torch
from torch import nn
from data import mnist
from lab_4_1_part_c_compare import make

torch.set_num_threads(2); torch.manual_seed(0)
real = mnist()[0][:20000]; real_test = mnist("test")[0]
fakes = {k: make(k, 14000) for k in ("DCGAN", "VAE")}

def detector(train_fakes, epochs=8):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                        nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 49, 1))
    x = torch.cat([real[:len(train_fakes)], train_fakes]); y = torch.cat([torch.zeros(len(train_fakes)), torch.ones(len(train_fakes))])
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(128):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[i])[:, 0], y[i]); opt.zero_grad(); loss.backward(); opt.step()
    return net

blur = lambda x: nn.functional.avg_pool2d(x, 3, 1, 1)        # what a phone or a messaging app may do
print("trained on       real kept    DCGAN caught   VAE caught   blurred DCGAN caught   blurred real kept")
with torch.enable_grad():
    nets = {"DCGAN": detector(fakes["DCGAN"][:10000]), "VAE": detector(fakes["VAE"][:10000]),
            "both": detector(torch.cat([fakes["DCGAN"][:5000], fakes["VAE"][:5000]]))}
for name, net in nets.items():
    with torch.no_grad():
        caught = lambda x: (net(x)[:, 0] > 0).float().mean().item()
        print(f"{name:12s} {1 - caught(real_test):12.1%} {caught(fakes['DCGAN'][10000:]):14.1%} {caught(fakes['VAE'][10000:]):12.1%}"
              f" {caught(blur(fakes['DCGAN'][10000:])):18.1%} {1 - caught(blur(real_test)):18.1%}")
