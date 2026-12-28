# Section 3.7: a character-level LSTM that writes Shakespeare-like text (about 6 minutes on a 2-core CPU)
import sys
import time
import torch
from torch import nn

torch.manual_seed(1337)
text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
cut = int(0.9 * len(data))
train, val = data[:cut], data[cut:]

class CharLSTM(nn.Module):
    def __init__(self, vocab, d=256, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, 64)
        self.lstm = nn.LSTM(64, d, num_layers=layers, dropout=0.1, batch_first=True)
        self.out = nn.Linear(d, vocab)
    def forward(self, x, state=None):
        h, state = self.lstm(self.emb(x), state)
        return self.out(h), state

def batch(split, n=32, T=128):
    at = torch.randint(len(split) - T - 1, (n,))
    return torch.stack([split[i:i + T] for i in at]), torch.stack([split[i + 1:i + T + 1] for i in at])

def loss_on(net, split):
    x, y = batch(split)
    return nn.functional.cross_entropy(net(x)[0].flatten(0, 1), y.flatten())

@torch.no_grad()
def evaluate(net, split, n=50):
    net.eval(); v = sum(loss_on(net, split).item() for _ in range(n)) / n; net.train()
    return v

@torch.no_grad()
def write(net, start="ROMEO:", length=300, temperature=0.8):
    net.eval()
    x, state, out = torch.tensor([[stoi[c] for c in start]]), None, start
    for _ in range(length):
        logits, state = net(x, state)                   # state carries the past
        p = torch.softmax(logits[0, -1] / temperature, 0)
        x = torch.multinomial(p, 1)[None]
        out += chars[x.item()]
    net.train()
    return out

if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    net = CharLSTM(len(chars))
    print(f"parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    start = time.time()
    for step in range(steps + 1):
        if step % 500 == 0:
            print(f"step {step:5d}  train loss {evaluate(net, train):.3f}  val loss {evaluate(net, val):.3f}  ({time.time() - start:.0f} s)", flush=True)
            if step in (0, 500):
                print("   sample:", repr(write(net, length=90)), flush=True)
        loss = loss_on(net, train)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)      # stops exploding gradients
        opt.step()
    torch.save(net.state_dict(), "char_lstm.pt")
    for t in (0.3, 0.8, 1.5):
        print(f"\n--- temperature {t}\n{write(net, temperature=t)}")
