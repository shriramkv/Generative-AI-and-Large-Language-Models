# Lab 4.1 Part A: a variational autoencoder on MNIST (about 3 minutes on a 2-core CPU)
import sys
import time
import torch
from torch import nn
from data import mnist, save_grid

class VAE(nn.Module):
    def __init__(self, latent=16):
        super().__init__()
        self.latent = latent
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(784, 400), nn.ReLU(), nn.Linear(400, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent, 400), nn.ReLU(), nn.Linear(400, 784))
    def encode(self, x):
        return self.enc(x).chunk(2, -1)                      # mean, log variance
    def decode(self, z):
        return torch.sigmoid(self.dec(z)).view(-1, 1, 28, 28)
    def forward(self, x):
        mu, logvar = self.encode(x)
        sigma = torch.exp(0.5 * logvar)
        z = mu + sigma * torch.randn_like(mu)                # the reparameterisation trick
        return self.dec(z), mu, logvar

def losses(net, x):
    logits, mu, logvar = net(x)
    bce = nn.functional.binary_cross_entropy_with_logits
    rec = bce(logits, x.flatten(1), reduction="sum") / len(x)
    kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum() / len(x)
    return rec, kl

def train(latent, beta=1.0, epochs=15, verbose=True):
    torch.manual_seed(0)
    x, xt = mnist()[0], mnist("test")[0]
    net = VAE(latent); opt = torch.optim.Adam(net.parameters(), 1e-3); start = time.time()
    for epoch in range(epochs):
        for xb in x[torch.randperm(len(x))].split(128):
            rec, kl = losses(net, xb)
            opt.zero_grad(); (rec + beta * kl).backward(); opt.step()
        if verbose and epoch % 5 == 4:
            with torch.no_grad():
                rec, kl = losses(net, xt)
            print(f"latent {latent} beta {beta}: epoch {epoch + 1}  reconstruction {rec:.1f}  KL {kl:.1f}  total {rec + kl:.1f}  ({time.time() - start:.0f} s)", flush=True)
    return net

if __name__ == "__main__":
    torch.set_num_threads(2)
    net = train(16)
    torch.save(net.state_dict(), "vae.pt")
    xt = mnist("test")[0]
    with torch.no_grad():
        save_grid(torch.cat([xt[:10], net.decode(net.encode(xt[:10])[0])]), "vae_reconstruction.png")
        torch.manual_seed(1); save_grid(net.decode(torch.randn(40, 16)), "vae_samples.png")
        a, b = net.encode(xt[[1, 0]])[0]                     # walk from a 2 to a 7
        save_grid(net.decode(torch.stack([a + t * (b - a) for t in torch.linspace(0, 1, 10)])), "vae_walk.png")
    # The same network without the KL term is an ordinary autoencoder: it copies well and samples badly
    ae = train(16, beta=0.0)
    torch.save(ae.state_dict(), "ae.pt")
    with torch.no_grad():
        torch.manual_seed(1); save_grid(ae.decode(torch.randn(40, 16)), "ae_samples.png")
        s = ae.encode(xt)[0]; print("autoencoder codes: std per dimension", s.std(0).mean().round(decimals=1).item(), " VAE:", net.encode(xt)[0].std(0).mean().round(decimals=2).item())
    two = train(2)                                           # two latent numbers can be drawn as a map
    torch.save(two.state_dict(), "vae2.pt")
    with torch.no_grad():
        q = torch.distributions.Normal(0, 1).icdf(torch.linspace(0.04, 0.96, 12))
        save_grid(two.decode(torch.stack([torch.stack([i, -j]) for j in q for i in q])), "vae_map.png", 12)
