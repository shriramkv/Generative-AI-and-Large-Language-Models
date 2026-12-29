# Sections 5.4 to 5.7 and Lab 5.1: rebuild MiniGPT with one part changed at a time and compare
# Usage: python sec_5_7_variants.py [name ...]    (about 3 to 5 minutes per variant on one CPU core)
import json
import math
import pathlib
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F

text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text]); cut = int(0.9 * len(data))
BASE = dict(d=128, heads=4, kv=4, layers=4, block=64, lr=3e-4, pos="learned", mask=True, residual=True, norm=True, scale=True, experts=1, steps=1500)
VARIANTS = {
    "baseline": {}, "no positions": dict(pos="none"), "RoPE": dict(pos="rope"), "ALiBi": dict(pos="alibi"),
    "no residuals": dict(residual=False), "no layer norm": dict(norm=False), "no causal mask": dict(mask=False),
    "1 head": dict(heads=1, kv=1), "8 heads": dict(heads=8, kv=8),
    "GQA, 2 groups": dict(kv=2), "multi-query": dict(kv=1), "MoE, best 2 of 4": dict(experts=4),
    # the same context length, learning rate and number of steps as the LSTM of Section 3.7
    "LSTM settings": dict(block=128, lr=2e-3, steps=3000), "LSTM settings, RoPE": dict(block=128, lr=2e-3, steps=3000, pos="rope"),
}

def rotate(x):                                               # RoPE: turn each pair of numbers by an angle that grows with position
    T, D = x.shape[-2:]
    angle = torch.arange(T)[:, None] / 10000 ** (torch.arange(0, D, 2) / D)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1).flatten(-2)

class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.size = c, c["d"] // c["heads"]
        self.q = nn.Linear(c["d"], c["d"])
        self.kv = nn.Linear(c["d"], 2 * c["kv"] * self.size)     # fewer key and value heads than query heads in GQA
        self.out = nn.Linear(c["d"], c["d"])
    def forward(self, x):
        c, (B, T, _) = self.c, x.shape
        q = self.q(x).view(B, T, c["heads"], self.size).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2 * c["kv"], self.size).transpose(1, 2).chunk(2, 1)
        if c["pos"] == "rope":
            q, k = rotate(q), rotate(k)
        k, v = (t.repeat_interleave(c["heads"] // c["kv"], 1) for t in (k, v))   # each group shares one key and value head
        s = q @ k.transpose(-2, -1) / math.sqrt(self.size)
        if c["pos"] == "alibi":
            gap = torch.arange(T)[:, None] - torch.arange(T)[None]
            slope = 2.0 ** (-8 * torch.arange(1, c["heads"] + 1) / c["heads"])
            s = s - slope[:, None, None] * gap.clamp(min=0)
        if c["mask"]:
            s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
        return self.out((s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, -1))

class FFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = c["experts"]
        make = lambda: nn.Sequential(nn.Linear(c["d"], 4 * c["d"]), nn.GELU(), nn.Linear(4 * c["d"], c["d"]))
        self.experts = nn.ModuleList(make() for _ in range(self.n))
        self.router = nn.Linear(c["d"], self.n, bias=False) if self.n > 1 else None
    def forward(self, x):
        if self.n == 1:
            return self.experts[0](x)
        flat = x.reshape(-1, x.shape[-1]); out = torch.zeros_like(flat)
        score, pick = self.router(flat).topk(2, -1)          # the two best experts for each token
        weight = score.softmax(-1)
        self.share = torch.bincount(pick.flatten(), minlength=self.n) / pick.numel()
        for e, expert in enumerate(self.experts):
            row, slot = (pick == e).nonzero(as_tuple=True)
            if len(row):
                out = out.index_add(0, row, weight[row, slot, None] * expert(flat[row]))
        return out.view_as(x)

class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(len(chars), c["d"])
        self.pos = nn.Embedding(c["block"], c["d"]) if c["pos"] == "learned" else None
        norm = lambda: nn.LayerNorm(c["d"]) if c["norm"] else nn.Identity()
        self.blocks = nn.ModuleList(nn.ModuleList([norm(), Attention(c), norm(), FFN(c)]) for _ in range(c["layers"]))
        self.ln = norm()
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0, 0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
    def forward(self, idx):
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(idx.shape[1]))
        for n1, attention, n2, ffn in self.blocks:
            if self.c["residual"]:
                x = x + attention(n1(x)); x = x + ffn(n2(x))
            else:
                x = ffn(n2(attention(n1(x))))
        return self.ln(x) @ self.tok.weight.T                # tied output layer

def batch(split, block, n=32):
    src = data[:cut] if split == "train" else data[cut:]
    at = torch.randint(len(src) - block - 1, (n,))
    return torch.stack([src[i:i + block] for i in at]), torch.stack([src[i + 1:i + block + 1] for i in at])

@torch.no_grad()
def write(net, n=60, start="ROMEO:"):
    idx = torch.tensor([[stoi[ch] for ch in start]])
    for _ in range(n):
        p = (net(idx[:, -net.c["block"]:])[0, -1] / 0.8).softmax(-1)
        idx = torch.cat([idx, torch.multinomial(p, 1)[None]], 1)
    return "".join(chars[i] for i in idx[0].tolist())

def run(name, **extra):
    c = {**BASE, **VARIANTS.get(name, {}), **extra}
    torch.manual_seed(42)
    net = GPT(c); opt = torch.optim.AdamW(net.parameters(), c["lr"], weight_decay=0.1); start = time.time()
    loss_on = lambda split: F.cross_entropy(net((b := batch(split, c["block"]))[0]).flatten(0, 1), b[1].flatten())
    for _ in range(c["steps"]):
        loss = loss_on("train")
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    with torch.no_grad():
        r = dict(params=sum(p.numel() for p in net.parameters()), seconds=round(time.time() - start),
                 **{s: round(sum(loss_on(s).item() for _ in range(100)) / 100, 3) for s in ("train", "val")})
    if c["experts"] > 1:
        r["share"] = [[round(v, 2) for v in b[3].share.tolist()] for b in net.blocks]
    r["sample"] = write(net)
    print(name, r, flush=True)
    return r

if __name__ == "__main__":
    torch.set_num_threads(1)
    file = pathlib.Path("variants.json")
    for name in sys.argv[1:] or list(VARIANTS)[:12]:
        r = run(name)
        done = json.loads(file.read_text()) if file.exists() else {}
        done[name] = r; file.write_text(json.dumps(done, indent=1))
