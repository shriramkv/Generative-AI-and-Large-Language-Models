# Section 4.6: a conditional DCGAN that draws the digit you ask for (about 10 minutes on a 2-core CPU)
import sys
import time
import torch
from torch import nn
from data import mnist, save_grid
from lab_4_1_part_b_dcgan import Z, generator, discriminator, initialise

class CondG(nn.Module):
    def __init__(self):
        super().__init__()
        self.label = nn.Embedding(10, Z)
        self.body = generator(1, 28)
    def forward(self, z, y):
        return self.body(z * self.label(y))                  # the label reshapes the noise

class CondD(nn.Module):
    def __init__(self):
        super().__init__()
        self.label = nn.Embedding(10, 28 * 28)
        self.body = discriminator(2, 28)
    def forward(self, x, y):
        return self.body(torch.cat([x, self.label(y).view(-1, 1, 28, 28)], 1))    # the label is an extra channel

if __name__ == "__main__":
    torch.manual_seed(0); torch.set_num_threads(2)
    x, y = mnist(); x = x * 2 - 1
    G, D = CondG().apply(initialise), CondD().apply(initialise)
    og = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999)); od = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    bce = nn.functional.binary_cross_entropy_with_logits
    start = time.time()
    for epoch in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
        for idx in torch.randperm(len(x)).split(128):
            r, c, n = x[idx], y[idx], len(idx)
            f = G(torch.randn(n, Z), c)
            dr, df = D(r, c), D(f.detach(), c)
            loss = bce(dr, torch.full_like(dr, 0.9)) + bce(df, torch.zeros_like(df))
            od.zero_grad(); loss.backward(); od.step()
            df = D(f, c); loss = bce(df, torch.ones_like(df))
            og.zero_grad(); loss.backward(); og.step()
        print(f"epoch {epoch + 1} ({time.time() - start:.0f} s)", flush=True)
    G.eval(); torch.manual_seed(1)
    with torch.no_grad():
        save_grid((G(torch.randn(50, Z), torch.arange(10).repeat(5)) + 1) / 2, "cgan.png")
    torch.save(G.state_dict(), "cgan.pt")
