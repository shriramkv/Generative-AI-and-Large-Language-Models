# Loads the image sets used in this chapter. MNIST (11 MB) is downloaded on first use.
import gzip
import pathlib
import urllib.request
import numpy as np
import torch

HERE = pathlib.Path(__file__).parent / "data"
URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"

def mnist(split="train"):
    """Images as (N, 1, 28, 28) floats from 0 to 1, and labels."""
    HERE.mkdir(exist_ok=True)
    out = []
    for kind, skip in (("images-idx3", 16), ("labels-idx1", 8)):
        name = f"{'train' if split == 'train' else 't10k'}-{kind}-ubyte.gz"
        if not (HERE / name).exists():
            urllib.request.urlretrieve(URL + name, HERE / name)
        out.append(np.frombuffer(gzip.decompress((HERE / name).read_bytes())[skip:], np.uint8))
    return torch.tensor(out[0].reshape(-1, 1, 28, 28) / 255, dtype=torch.float32), torch.tensor(out[1].astype("int64"))

def cifar_ships():
    """The 5,000 ship pictures of CIFAR-10 as (N, 3, 32, 32) floats from 0 to 1 (170 MB download on first use)."""
    cache = HERE / "cifar_ship.npz"
    if not cache.exists():
        from torchvision.datasets import CIFAR10
        full = CIFAR10(HERE, train=True, download=True)
        np.savez_compressed(cache, images=full.data[np.array(full.targets) == 8])
    return torch.tensor(np.load(cache)["images"].transpose(0, 3, 1, 2) / 255, dtype=torch.float32)

def save_grid(images, name, columns=10):
    """Save a batch of images (values 0 to 1) as one PNG."""
    from PIL import Image
    x = images.clamp(0, 1).cpu().numpy()
    n, c, h, w = x.shape
    rows = n // columns
    sheet = np.ones((c, rows * (h + 2), columns * (w + 2)))
    for i in range(rows * columns):
        r, k = divmod(i, columns)
        sheet[:, r * (h + 2):r * (h + 2) + h, k * (w + 2):k * (w + 2) + w] = x[i]
    sheet = (sheet.transpose(1, 2, 0) * 255).astype("uint8")
    Image.fromarray(sheet[..., 0] if c == 1 else sheet).save(name)
