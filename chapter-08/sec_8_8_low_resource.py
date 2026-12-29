"""Section 8.8: does knowing Hindi help a model to learn Marathi? Needs mini_gpt.py and input.txt from chapter-05.
Hindi and Marathi news text: the NLTK "indian" corpus. About 20 minutes on two CPU cores."""
import copy, io, json, math, urllib.request, zipfile
import torch

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/indian.zip"
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read()))
def read(name):
    lines = [l for l in z.read(f"indian/{name}.pos").decode("utf-8").splitlines() if "_" in l and not l.startswith("<")]
    return "\n".join(" ".join(w.rsplit("_", 1)[0] for w in l.split()) for l in lines)
hindi, marathi = read("hindi"), read("marathi")
english = open("input.txt", encoding="utf-8").read()[:len(hindi)]          # the same amount of English
print(f"characters: Hindi {len(hindi):,}, Marathi {len(marathi):,}, English {len(english):,}")
print(f"distinct characters: Marathi {len(set(marathi))}, of which also in Hindi {len(set(marathi) & set(hindi))}, in English {len(set(marathi) & set(english))}")

chars = sorted(set(hindi + marathi + english)); stoi = {c: i for i, c in enumerate(chars)}
ids = lambda s: torch.tensor([stoi[c] for c in s])
g = {}
exec(open("mini_gpt.py", encoding="utf-8").read().split("# ---------------- 6. Training")[0]
     .replace("vocab_size = len(chars)", f"vocab_size = {len(chars)}"), g)
MiniGPT, B = g["MiniGPT"], g["block_size"]
torch.set_num_threads(2); torch.set_flush_denormal(True)       # tiny numbers slow a CPU down badly

def batch(src, n=32, gen=None):
    i = torch.randint(len(src) - B - 1, (n,), generator=gen)
    return torch.stack([src[k:k + B] for k in i]), torch.stack([src[k + 1:k + B + 1] for k in i])
@torch.no_grad()
def loss_on(m, src):
    m.eval(); gen = torch.Generator().manual_seed(0)
    v = sum(m(*batch(src, 64, gen))[1].item() for _ in range(8)) / 8
    m.train(); return v
def train(m, src, val, steps, lr, every=25):
    """Train, and hand back the model from its best moment (early stopping)."""
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    best, state = loss_on(m, val), copy.deepcopy(m.state_dict())
    for s in range(1, steps + 1):
        loss = m(*batch(src))[1]; opt.zero_grad(); loss.backward(); opt.step()
        if s % every == 0:
            v = loss_on(m, val)
            if v < best: best, state = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(state)
    return best

mar = ids(marathi); val, pool = mar[-20_000:], mar[:-20_000]
torch.manual_seed(0); blank = MiniGPT()
starts = {"from scratch": blank}
for name, text in (("after English", english), ("after Hindi", hindi)):
    t = ids(text); m = copy.deepcopy(blank); torch.manual_seed(1)
    own = train(m, t[:-5000], t[-5000:], 800, 1e-3); starts[name] = m
    print(f"{name}: loss on its own language {own:.2f}, on Marathi before any Marathi training {loss_on(m, val):.2f}", flush=True)
out = {}
for n in (8_000, 32_000, len(pool)):
    row = {}
    for name, m0 in starts.items():
        m = copy.deepcopy(m0); torch.manual_seed(2)
        row[name] = round(train(m, pool[:n], val, 600, 5e-4), 3)
    out[n] = row; print(f"{n:7,d} characters of Marathi:", row, flush=True)
json.dump(out, open("low_resource.json", "w"))
