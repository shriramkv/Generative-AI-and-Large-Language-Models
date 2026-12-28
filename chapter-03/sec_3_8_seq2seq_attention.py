# Section 3.8: an encoder-decoder with and without attention, on reversing a sequence of letters
import json
import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)

# --- Solved Example 3.8: attention by hand, with dot-product scores
memory = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])      # one row per input word
s = np.array([1.0, 0.5])                                     # what the decoder is looking for
score = memory @ s
alpha = np.exp(score) / np.exp(score).sum()
print("scores", score, " weights", alpha.round(4), " context", (alpha @ memory).round(4))

# --- The experiment
LETTERS, BOS, D = 26, 26, 64

class Seq2Seq(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.emb = nn.Embedding(LETTERS + 1, 32)
        self.encoder = nn.GRU(32, D, batch_first=True)
        self.decoder = nn.GRU(32, D, batch_first=True)
        self.Ws, self.Wh, self.v = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, 1, bias=False)
        self.out = nn.Linear(2 * D if attention else D, LETTERS)
    def forward(self, src, tgt):                             # teacher forcing: tgt is the shifted answer
        memory, last = self.encoder(self.emb(src))           # memory (B, S, D); last is the single summary
        s, _ = self.decoder(self.emb(tgt), last)             # (B, T, D)
        if not self.attention:
            return self.out(s), None
        score = self.v(torch.tanh(self.Ws(s)[:, :, None] + self.Wh(memory)[:, None]))[..., 0]   # (B, T, S)
        alpha = score.softmax(-1)
        context = alpha @ memory                             # a fresh summary for every output step
        return self.out(torch.cat([s, context], -1)), alpha

def batch(length, n=64):
    src = torch.randint(0, LETTERS, (n, length))
    answer = src.flip(1)
    return src, torch.cat([torch.full((n, 1), BOS), answer[:, :-1]], 1), answer

@torch.no_grad()
def accuracy(net, length, n=1000):                           # letters right when the model feeds on its own output
    src, tgt, answer = batch(length, n)
    tgt = tgt.clone()
    for t in range(length):
        guess = net(src, tgt[:, :t + 1])[0][:, -1].argmax(-1)
        if t + 1 < length:
            tgt[:, t + 1] = guess
    pred = torch.cat([tgt[:, 1:], guess[:, None]], 1)
    return (pred == answer).float().mean().item()

results = {}
for attention in (False, True):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = Seq2Seq(attention); opt = torch.optim.Adam(net.parameters(), 2e-3)
    for step in range(6000):
        src, tgt, answer = batch(int(rng.integers(2, 25)))
        loss = nn.functional.cross_entropy(net(src, tgt)[0].flatten(0, 1), answer.flatten())
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    name = "with attention" if attention else "single summary vector"
    results[name] = {L: round(accuracy(net, L), 4) for L in (4, 8, 12, 16, 20, 24, 30)}
    print(name, sum(p.numel() for p in net.parameters()), "parameters", results[name], flush=True)
word = "attention"
src = torch.tensor([[ord(c) - 97 for c in word]])
tgt = torch.cat([torch.tensor([[BOS]]), src.flip(1)[:, :-1]], 1)
with torch.no_grad():
    logits, alpha = net(src, tgt)
print("output:", "".join(chr(97 + i) for i in logits[0].argmax(-1).tolist()))
print(np.round(alpha[0].numpy(), 2))
json.dump({"accuracy": results, "word": word, "alpha": alpha[0].tolist()}, open("seq2seq_results.json", "w"))
