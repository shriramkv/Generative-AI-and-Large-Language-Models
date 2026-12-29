"""Section 7.3: does writing the steps help? Two identical tiny transformers learn the same sums.
One is taught to answer at once, the other to write each intermediate result first.
Task: work from left to right and keep only the last digit, e.g. 3+4*2+5*7= (3+4=7, 7*2=4, 4+5=9, 9*7=3).
Takes about 10 minutes on two CPU cores."""
import json, random, time
from collections import Counter
import torch, torch.nn as nn, torch.nn.functional as F

CHARS = "0123456789+*=>."
S = {c: i for i, c in enumerate(CHARS)}
K, MAXLEN = 6, 32                                   # six operations per problem

def problem(rng):
    x = rng.randrange(10); text, steps = str(x), []
    for _ in range(K):
        op, d = rng.choice("+*"), rng.randrange(1, 10)
        x = (x + d if op == "+" else x * d) % 10
        text += op + str(d); steps.append(str(x))
    return text + "=", steps

def target(steps, show):
    return (">".join(steps) if show else steps[-1]) + "."

class Tiny(nn.Module):
    def __init__(self, d=96, heads=4, layers=3):
        super().__init__()
        self.tok, self.pos = nn.Embedding(len(CHARS), d), nn.Embedding(MAXLEN, d)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, len(CHARS))
    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        return self.out(self.body(self.tok(x) + self.pos(torch.arange(T)), mask=mask))

def batch(rng, n, show):
    X, Y = torch.zeros(n, MAXLEN - 1, dtype=torch.long), torch.full((n, MAXLEN - 1), -100)
    for i in range(n):
        q, steps = problem(rng)
        ids = [S[c] for c in q + target(steps, show)]
        X[i, :len(ids) - 1] = torch.tensor(ids[:-1])
        Y[i, len(q) - 1:len(ids) - 1] = torch.tensor(ids[len(q):])          # learn only the answer part
    return X, Y

@torch.no_grad()
def answer(model, questions, T=0.0, gen=None):
    x = torch.tensor([[S[c] for c in q] for q in questions])
    for _ in range(MAXLEN - x.size(1)):
        logits = model(x)[:, -1]
        nxt = logits.argmax(-1, keepdim=True) if T == 0 else torch.multinomial(F.softmax(logits / T, -1), 1, generator=gen)
        x = torch.cat([x, nxt], 1)
    outs = ["".join(CHARS[i] for i in row).split("=")[1].split(".")[0] for row in x.tolist()]
    return [(o, o.split(">")[-1]) for o in outs]

rng = random.Random(123)
TEST = [problem(rng) for _ in range(1000)]
Q, GOLD = [q for q, _ in TEST], [s[-1] for _, s in TEST]
acc = lambda ans: sum(a == g for a, g in zip(ans, GOLD)) / len(GOLD)

def train(show, steps=4000, stops=()):
    torch.manual_seed(0); r = random.Random(0)
    model = Tiny(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history, saved, t0 = [], {}, time.time()
    for step in range(1, steps + 1):
        X, Y = batch(r, 128, show)
        loss = F.cross_entropy(model(X).transpose(1, 2), Y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 or step in stops:
            a = acc([y for _, y in answer(model, Q)])
            history.append((step, a)); print("steps shown" if show else "direct     ", step, f"{loss.item():.3f} accuracy {a:.1%}  {time.time() - t0:.0f} s", flush=True)
            if step in stops: saved[step] = {k: v.clone() for k, v in model.state_dict().items()}
    return model, history, saved

if __name__ == "__main__":
    torch.set_num_threads(2)
    direct, h1, _ = train(False)
    shown, h2, saved = train(True, stops=(200, 275))
    print("always guessing the commonest answer:", Counter(GOLD).most_common(1)[0][1] / len(GOLD))
    print("parameters in each:", sum(p.numel() for p in direct.parameters()))
    out = {"direct": h1, "shown": h2}
    for q in Q[:3]: print(q, "direct:", answer(direct, [q])[0][0], " with steps:", answer(shown, [q])[0][0], " correct:", GOLD[Q.index(q)])

    # program-aided: the model only has to copy the sum; Python does the arithmetic
    def run(q):
        x = int(q[0])
        for op, d in zip(q[1:-1:2], q[2:-1:2]): x = (x + int(d) if op == "+" else x * int(d)) % 10
        return str(x)
    print("program-aided:", acc([run(q) for q in Q]))

    # self-consistency, on half-trained models that still make mistakes
    for step, state in saved.items():
        m = Tiny(); m.load_state_dict(state)
        gen = torch.Generator().manual_seed(1)
        samples = [[a for _, a in answer(m, Q, T=1.0, gen=gen)] for _ in range(21)]
        row = {"greedy": acc([a for _, a in answer(m, Q)])}
        for n in (1, 3, 5, 11, 21):
            votes = [Counter(s[i] for s in samples[:n]).most_common(1)[0] for i in range(len(Q))]
            row[n] = acc([v for v, _ in votes])
        bands = {}
        for i in range(len(Q)):
            v, c = Counter(s[i] for s in samples[:5]).most_common(1)[0]
            bands.setdefault(c, []).append(v == GOLD[i])
        row["agreement of 5"] = {c: (len(b), round(sum(b) / len(b), 3)) for c, b in sorted(bands.items())}
        print("half-trained at", step, row); out[f"vote{step}"] = row
    json.dump(out, open("show_your_work.json", "w"))
