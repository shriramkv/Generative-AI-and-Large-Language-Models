# Lab 4.1 Part B: a DCGAN. Usage: python lab_4_1_part_b_dcgan.py mnist | cifar [epochs]
import sys
import time
import torch
from torch import nn
from data import mnist, cifar_ships, save_grid

Z = 64

def generator(channels, size, d=64):
    s = size // 4                                            # 7 for MNIST, 8 for CIFAR
    return nn.Sequential(
        nn.Linear(Z, 2 * d * s * s), nn.Unflatten(1, (2 * d, s, s)), nn.BatchNorm2d(2 * d), nn.ReLU(),
        nn.ConvTranspose2d(2 * d, d, 4, 2, 1), nn.BatchNorm2d(d), nn.ReLU(),
        nn.ConvTranspose2d(d, channels, 4, 2, 1), nn.Tanh())

def discriminator(channels, size, d=64):
    s = size // 4
    return nn.Sequential(
        nn.Conv2d(channels, d, 4, 2, 1), nn.LeakyReLU(0.2), nn.Dropout2d(0.25),
        nn.Conv2d(d, 2 * d, 4, 2, 1), nn.BatchNorm2d(2 * d), nn.LeakyReLU(0.2), nn.Dropout2d(0.25),
        nn.Flatten(), nn.Linear(2 * d * s * s, 1))

def initialise(m):                                           # the DCGAN paper's recipe
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0, 0.02)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "mnist"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else (10 if which == "mnist" else 100)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); torch.set_num_threads(2)
    x = (mnist()[0] if which == "mnist" else cifar_ships()) * 2 - 1      # tanh range
    G = generator(*x.shape[1:3]).apply(initialise).to(device)
    D = discriminator(*x.shape[1:3]).apply(initialise).to(device)
    print("parameters: G", sum(p.numel() for p in G.parameters()), " D", sum(p.numel() for p in D.parameters()))
    opt_g = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    bce = nn.functional.binary_cross_entropy_with_logits
    fixed = torch.randn(40, Z, device=device); start = time.time()
    for epoch in range(epochs):
        sums = torch.zeros(4); batches = 0
        for real in x[torch.randperm(len(x))].split(128):
            real = real.to(device); n = len(real)
            if which == "cifar":                             # double the data with mirror images
                real = torch.where(torch.rand(n, 1, 1, 1, device=device) < 0.5, real, real.flip(3))
            # 1. Teach the discriminator: real is 1, fake is 0
            fake = G(torch.randn(n, Z, device=device))
            d_real, d_fake = D(real), D(fake.detach())
            loss_d = bce(d_real, torch.full_like(d_real, 0.9)) + bce(d_fake, torch.zeros_like(d_fake))
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()
            # 2. Teach the generator to be called real
            d_fake2 = D(fake)
            loss_g = bce(d_fake2, torch.ones_like(d_fake2))
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()
            sums += torch.tensor([loss_d.item(), loss_g.item(), d_real.sigmoid().mean().item(), d_fake.sigmoid().mean().item()]); batches += 1
        if which == "mnist" or epoch % 10 == 9 or epoch == 0:
            a = (sums / batches).tolist()
            print(f"epoch {epoch + 1:3d}  D loss {a[0]:.3f}  G loss {a[1]:.3f}  D(real) {a[2]:.2f}  D(fake) {a[3]:.2f}  ({time.time() - start:.0f} s)", flush=True)
            G.eval()
            with torch.no_grad():
                save_grid((G(fixed) + 1) / 2, f"dcgan_{which}_{epoch + 1:03d}.png")
            G.train()
    torch.save(G.cpu().state_dict(), f"dcgan_{which}.pt")
