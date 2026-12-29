"""Sections 10.5 to 10.7: a small model that learns invented birthplaces, some often, some once, some never.
Trains and saves two models: `plain`, and `taught`, which also saw examples of saying "not known". Needs torch. About 6 minutes."""
import json, random
import torch, torch.nn.functional as F
from tiny_lm import TinyLM
torch.set_num_threads(2)
FIRST = [f"first{i}" for i in range(80)]; LAST = [f"last{i}" for i in range(80)]; CITY = [f"city{i}" for i in range(40)]
WORDS = ["<pad>", "where", "was", "born", "?", ":", "in", "is", "the", "birthplace", "from", "not", "known", "."] + FIRST + LAST + CITY
ID = {w: i for i, w in enumerate(WORDS)}; CITY_IDS = [ID[c] for c in CITY]; LENGTH = 12
TIMES = {"often": 20, "sometimes": 5, "once": 1, "never": 0}
rng = random.Random(0)
home = {l: rng.sample(CITY, 3) for l in LAST}                        # families cluster: a surname is a hint, not an answer
names = rng.sample([(f, l) for f in FIRST for l in LAST], 2400)
people = [{"name": n, "city": rng.choice(home[n[1]]) if rng.random() < 0.6 else rng.choice(CITY), "group": g}
          for n, g in zip(names, [g for g in TIMES for _ in range(400)] + ["declined"] * 400 + ["spare"] * 400)]
def prompt(n): return ["where", "was", n[0], n[1], "born", "?", ":"]
def answers(c): return [["in", c, "."], [c, "is", "the", "birthplace", "."], ["from", c, "."]]
def ids(ws): return [ID[w] for w in ws] + [0] * (LENGTH - len(ws))

def train(taught, passes=12, seed=0):
    torch.manual_seed(seed); r = random.Random(seed)
    lines = [prompt(p["name"]) + r.choice(answers(p["city"])) for p in people for _ in range(TIMES.get(p["group"], 0))]
    if taught: lines += [prompt(p["name"]) + ["not", "known", "."] for p in people if p["group"] == "declined"]
    X = torch.tensor([ids(l) for l in lines]); m = TinyLM(len(WORDS), LENGTH); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.01)
    for e in range(passes):
        tot = 0
        for b in torch.randperm(len(X)).split(64):
            x = X[b]; y = x[:, 1:].clone(); y[:, :6] = 0; loss = F.cross_entropy(m(x[:, :-1]).transpose(1, 2), y, ignore_index=0)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += loss.item() * len(b)
        print(f"  pass {e + 1:2d}  loss {tot / len(X):.3f}", flush=True)
    return m

@torch.no_grad()
def city_probs(m, group):
    """Probability of each city, summed over the ways of starting an answer, and of declining."""
    P = [p for p in people if p["group"] == group]; base = torch.tensor([[ID[w] for w in prompt(p["name"])] for p in P])
    first = m(base)[:, -1].softmax(-1); total = first[:, CITY_IDS].clone()
    for w in ("in", "from"):
        x = torch.cat([base, torch.full((len(P), 1), ID[w])], 1); total += first[:, [ID[w]]] * m(x)[:, -1].softmax(-1)[:, CITY_IDS]
    return total, first[:, ID["not"]], torch.tensor([CITY.index(p["city"]) for p in P])

def load(kind): m = TinyLM(len(WORDS), LENGTH); m.load_state_dict(torch.load(f"facts_{kind}.pt")); return m.eval()

if __name__ == "__main__":
    for kind in ("plain", "taught"):
        print(kind); m = train(kind == "taught"); torch.save(m.state_dict(), f"facts_{kind}.pt")
        for g in TIMES:
            p, no, y = city_probs(m, g); ans = p.max(1).values > no
            print(f"  {g:10s} right {(p.argmax(1) == y)[ans].sum().item() / len(y):.0%}   wrong {(p.argmax(1) != y)[ans].sum().item() / len(y):.0%}   declines {(~ans).float().mean():.0%}   mean confidence {p.max(1).values.mean():.0%}")
