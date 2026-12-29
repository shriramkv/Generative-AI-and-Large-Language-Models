"""A small transformer with hooks, used by the Chapter 10 experiments. Needs torch."""
import torch, torch.nn as nn, torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (z.view(B, T, self.h, C // self.h).transpose(1, 2) for z in self.qkv(self.n1(x)).chunk(3, -1))
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C))
        return x + self.ff(self.n2(x))

class TinyLM(nn.Module):
    def __init__(self, vocab, length, d=128, layers=4, heads=4):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(length, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers)); self.norm = nn.LayerNorm(d); self.head = nn.Linear(d, vocab)
    def forward(self, ids, edit=None, keep=False):
        """edit(layer, x) may replace the hidden states before each block and after the last; keep=True also returns them."""
        x, seen = self.tok(ids) + self.pos(torch.arange(ids.shape[1])), []
        for i, b in enumerate(self.blocks):
            if edit: x = edit(i, x)
            if keep: seen.append(x)
            x = b(x)
        if edit: x = edit(len(self.blocks), x)
        if keep: seen.append(x)
        out = self.head(self.norm(x)); return (out, seen) if keep else out
