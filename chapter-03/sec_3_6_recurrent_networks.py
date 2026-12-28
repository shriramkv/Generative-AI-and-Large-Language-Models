# Section 3.6: an LSTM step by hand, the memory test, and what a second direction buys
import re
import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)

# --- Solved Example 3.6: how a repeated factor shrinks a gradient
for f in (0.9, 0.5, 1.1):
    print(f"{f}^50 = {f ** 50:.2e}")

# --- Solved Example 3.7: one LSTM step with single numbers
sig = lambda x: 1 / (1 + np.exp(-x))
x, h, c = 1.0, 0.5, 0.8                                      # input, previous hidden state, previous cell state
f = sig(0.5 * x + 0.4 * h + 1.0)                             # forget gate (bias 1: remember by default)
i = sig(0.6 * x - 0.2 * h + 0.0)                             # input gate
g = np.tanh(0.8 * x + 0.3 * h + 0.0)                         # candidate
o = sig(0.3 * x + 0.7 * h + 0.1)                             # output gate
c_new = f * c + i * g
print(f"forget {f:.4f} input {i:.4f} candidate {g:.4f} output {o:.4f}  c = {c_new:.4f}  h = {o * np.tanh(c_new):.4f}")

lstm = nn.LSTM(input_size=100, hidden_size=128)
print("parameters: LSTM", sum(p.numel() for p in lstm.parameters()),
      " simple RNN", sum(p.numel() for p in nn.RNN(100, 128).parameters()))

# --- Memory test: read a symbol, then `gap` random distractors, then name the symbol
class Recall(nn.Module):
    def __init__(self, kind, symbols=8, d=64):
        super().__init__()
        self.emb = nn.Embedding(symbols + 11, 16)
        self.rnn = getattr(nn, kind)(16, d, batch_first=True)
        self.out = nn.Linear(d, symbols)
        if kind == "LSTM":
            with torch.no_grad():
                self.rnn.bias_ih_l0[d:2 * d] = 1.0           # open the forget gate at the start
    def forward(self, x):
        return self.out(self.rnn(self.emb(x))[0][:, -1])

def batch(gap, n=64):
    key = torch.randint(0, 8, (n, 1))
    noise = torch.randint(8, 18, (n, gap))
    return torch.cat([key, noise, torch.full((n, 1), 18)], 1), key[:, 0]

def recall(kind, gap, seed, steps=1500):
    torch.manual_seed(seed)
    net = Recall(kind); opt = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(steps):
        x, y = batch(gap)
        loss = nn.functional.cross_entropy(net(x), y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    with torch.no_grad():
        x, y = batch(gap, 2000)
        return (net(x).argmax(1) == y).float().mean().item()

print("gap   simple RNN        LSTM   (mean of 3 seeds, chance is 12.5%)")
for gap in (5, 10, 20, 40, 80):
    r = {k: [recall(k, gap, s) for s in range(3)] for k in ("RNN", "LSTM")}
    print(f"{gap:3d}   {np.mean(r['RNN']):9.1%}   {np.mean(r['LSTM']):9.1%}   ", {k: [round(a, 2) for a in v] for k, v in r.items()}, flush=True)

# --- One direction or two? Restore a hidden "a" or "an" from the first letters of the words around it
words = re.findall(r"[a-z]+", open("gutenberg.txt", encoding="utf-8").read().lower())
W, MASK = 5, 26
at = [k for k in range(W, len(words) - W) if words[k] in ("a", "an")]
X = torch.tensor([[MASK if j == k else ord(words[j][0]) - 97 for j in range(k - W, k + W + 1)] for k in at])
Y = torch.tensor([int(words[k] == "an") for k in at])
torch.manual_seed(0)
mix = torch.randperm(len(at)); X, Y = X[mix], Y[mix]
cut = int(0.8 * len(at))
print(f"\n{len(at):,} examples; always answering 'a' scores {1 - Y[cut:].float().mean():.1%}")
class Tagger(nn.Module):
    def __init__(self, layers, both, d=32):
        super().__init__()
        self.emb = nn.Embedding(27, 16)
        self.rnn = nn.LSTM(16, d, num_layers=layers, bidirectional=both, batch_first=True)
        self.out = nn.Linear(d * (2 if both else 1), 2)
    def forward(self, x):
        return self.out(self.rnn(self.emb(x))[0][:, W])      # the output at the hidden word
for name, layers, both in (("one direction, 1 layer", 1, False), ("one direction, 2 layers", 2, False),
                           ("bidirectional, 1 layer", 1, True), ("bidirectional, 2 layers", 2, True)):
    torch.manual_seed(0)
    net = Tagger(layers, both); opt = torch.optim.Adam(net.parameters(), 2e-3)
    for epoch in range(4):
        for idx in torch.randperm(cut).split(128):
            loss = nn.functional.cross_entropy(net(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (net(X[cut:]).argmax(1) == Y[cut:]).float().mean().item()
    print(f"{name:26s} {sum(p.numel() for p in net.rnn.parameters()):8,} recurrent parameters   {acc:.1%}", flush=True)
