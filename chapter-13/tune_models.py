"""Section 13.4: four ways to compose. A Markov chain, an LSTM and a small Transformer predict one sixteenth note at a time; a GAN draws 32 of them at once.
Run make_tunes.py first.    python tune_models.py          # about 10 minutes on a 2-core CPU; writes tune_models.json and four .wav files"""
import collections, json, math, random, time, wave
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
TUNES = json.load(open("tunes.json")); random.Random(0).shuffle(TUNES); TEST, TRAIN = TUNES[:40], TUNES[40:]
VOC = ["<s>"] + sorted({x for t in TUNES for x in t["steps"]}); ID = {v: i for i, v in enumerate(VOC)}; V, L = len(VOC), 128
ids = lambda t: [ID[x] for x in t["steps"]]
class Markov:
    """Predicts from the last 6 symbols, mixed with shorter contexts for safety."""
    def __init__(self, n=6):
        self.n, self.c = n, [collections.defaultdict(collections.Counter) for _ in range(n + 1)]
        for t in TRAIN:
            s = [0] * n + ids(t)
            for i in range(n, len(s)):
                for k in range(n + 1): self.c[k][tuple(s[i - k:i])][s[i]] += 1
    def probs(self, ctx):
        p = np.ones(V) / V; ctx = [0] * self.n + ctx
        for k in range(self.n + 1):
            c = self.c[k].get(tuple(ctx[len(ctx) - k:]))
            if c: m = sum(c.values()); lam = m / (m + 3 * len(c)); q = np.zeros(V); q[list(c)] = list(c.values()); p = lam * q / m + (1 - lam) * p
        return p
class LSTM(nn.Module):
    def __init__(self, h=192): super().__init__(); self.e, self.r, self.o, self.d = nn.Embedding(V, 64), nn.LSTM(64 + 16, h, 2, batch_first=True, dropout=0.3), nn.Linear(h, V), nn.Dropout(0.3); self.b = nn.Embedding(16, 16)
    def forward(self, x): return self.o(self.d(self.r(torch.cat([self.d(self.e(x)), self.b(torch.arange(x.shape[1]) % 16).expand(len(x), -1, -1)], 2))[0]))
class Transformer(nn.Module):
    """Decoder-only, with a learned bias for every distance between two notes, in the spirit of relative attention in the Music Transformer."""
    def __init__(self, d=128, heads=4, layers=3):
        super().__init__(); self.h, self.e, self.b = heads, nn.Embedding(V, d), nn.Embedding(16, d); self.q = nn.ModuleList(nn.Linear(d, 3 * d) for _ in range(layers)); self.p = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.rel = nn.Parameter(torch.zeros(layers, heads, 512)); self.f = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d), nn.Dropout(0.3)) for _ in range(layers)); self.n = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers)); self.d = nn.Dropout(0.3); self.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, V))
    def forward(self, x):
        n = x.shape[1]; i = torch.arange(n); dist = i[:, None] - i; mask = dist < 0; h = self.d(self.e(x) + self.b(i % 16))
        for l in range(len(self.q)):
            q, k, v = (z.view(len(x), n, self.h, -1).transpose(1, 2) for z in self.q[l](self.n[l](h)).chunk(3, 2))
            a = q @ k.transpose(2, 3) / math.sqrt(q.shape[-1]) + self.rel[l][:, dist.clamp(0)]
            h = h + self.d(self.p[l]((a.masked_fill(mask, -1e9).softmax(3) @ v).transpose(1, 2).flatten(2))); h = h + self.f[l](h)
        return self.o(h)
def fit(net, steps, lr=2e-3):
    r = random.Random(0); o = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05); s_ = torch.optim.lr_scheduler.OneCycleLR(o, lr, steps); best, t0 = (9, None), time.time(); data = [ids(t) for t in TRAIN]
    for s in range(steps):
        net.train(); rows = []
        for t in r.choices(data, weights=[len(d) for d in data], k=32):
            i = 16 * r.randrange((len(t) - L) // 16 + 1); rows.append(([0] if i == 0 else [t[i - 1]]) + t[i:i + L])
        x = torch.tensor(rows); l = F.cross_entropy(net(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); o.step(); s_.step()
    print(f"  {type(net).__name__}: {sum(p.numel() for p in net.parameters()):,} parameters, {time.time() - t0:.0f} s, last training loss {l.item() / math.log(2):.2f} bits", flush=True)
@torch.no_grad()
def bits(m):
    """Average surprise on unseen tunes, in bits for each sixteenth note, in the first 128 steps; second number: the last 64 of them."""
    rows = torch.tensor([ids(t)[:L] for t in TEST])
    if isinstance(m, Markov): z = np.array([[-math.log2(m.probs(r[:i])[r[i]]) for i in range(L)] for r in rows.tolist()])
    else: m.eval(); z = F.cross_entropy(m(torch.cat([torch.zeros(len(rows), 1).long(), rows[:, :-1]], 1)).transpose(1, 2), rows, reduction="none").numpy() / math.log(2)
    return float(z.mean()), float(z[:, 64:].mean())
@torch.no_grad()
def compose(m, n=100, temp=0.9, seed=0):
    g = torch.Generator().manual_seed(seed); x = torch.zeros(n, 1).long()
    for _ in range(L):
        p = torch.tensor(np.stack([m.probs(r[1:]) for r in x.tolist()])).float().log() if isinstance(m, Markov) else m.eval()(x)[:, -1]
        x = torch.cat([x, torch.multinomial((p / temp).softmax(1), 1, generator=g)], 1)
    return x[:, 1:].tolist()
class Gen(nn.Module):
    def __init__(self): super().__init__(); self.n = nn.Sequential(nn.Linear(64, 128 * 4), nn.ReLU(), nn.Unflatten(1, (128, 4)), *[m for a, b in ((128, 128), (128, 96), (96, 96)) for m in (nn.ConvTranspose1d(a, b, 4, 2, 1), nn.BatchNorm1d(b), nn.ReLU())], nn.Conv1d(96, V, 3, padding=1))
    def forward(self, z, hard=True): return F.gumbel_softmax(self.n(z).transpose(1, 2), 0.75, hard)
def gan(steps=2500):
    """Wasserstein GAN with gradient penalty (Section 4.6) on pieces of 32 sixteenth notes."""
    torch.manual_seed(0); G = Gen(); D = nn.Sequential(nn.Conv1d(V, 96, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv1d(96, 128, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv1d(128, 128, 4, 2, 1), nn.LeakyReLU(0.2), nn.Flatten(), nn.Linear(512, 1)); og, od = (torch.optim.Adam(m.parameters(), 2e-4, (0.5, 0.9)) for m in (G, D))
    P = F.one_hot(torch.tensor([ids(t)[i:i + 32] for t in TRAIN for i in range(0, len(t["steps"]) - 31, 16)]), V).float(); t0 = time.time()
    for s in range(steps):
        for _ in range(4):
            a, b = P[torch.randint(len(P), (64,))], G(torch.randn(64, 64)).detach(); e = torch.rand(64, 1, 1); m = (e * a + (1 - e) * b).requires_grad_(); d = lambda q: D(q.transpose(1, 2))
            gp = ((torch.autograd.grad(d(m).sum(), m, create_graph=True)[0].flatten(1).norm(2, 1) - 1) ** 2).mean(); l = d(b).mean() - d(a).mean() + 10 * gp; od.zero_grad(); l.backward(); od.step()
        l = -D(G(torch.randn(64, 64)).transpose(1, 2)).mean(); og.zero_grad(); l.backward(); og.step()
    print(f"  GAN: {time.time() - t0:.0f} s", flush=True); G.eval()
    with torch.no_grad(): return G(torch.randn(400, 64)).argmax(2).tolist()
SCALE = {0, 2, 4, 5, 7, 9, 11}; GRAMS = {k: {tuple(s[i:i + k]) for t in TRAIN for s in [ids(t)] for i in range(len(s) - k + 1)} for k in (16, 32)}
def measure(rows):
    """share of notes in the scale; bars that repeat an earlier bar of the same tune; 32-step passages that also occur in a training tune"""
    notes = [int(VOC[i]) for r in rows for i in r if VOC[i].isdigit()]; bars = [[tuple(r[i:i + 16]) for i in range(0, len(r), 16)] for r in rows]
    return dict(scale=sum(n % 12 in SCALE for n in notes) / len(notes), repeat=sum(b[i] in b[:i] for b in bars for i in range(1, len(b))) / sum(len(b) - 1 for b in bars), copied=sum(tuple(r[i:i + 32]) in GRAMS[32] for r in rows for i in range(0, len(r) - 31, 16)) / sum(len(range(0, len(r) - 31, 16)) for r in rows))
def play(row, name, step=0.11, sr=16000):
    out = np.zeros(int(sr * step * (len(row) + 8))); i = 0
    while i < len(row):
        j = i + 1
        while j < len(row) and VOC[row[j]] == "-": j += 1
        if VOC[row[i]].isdigit():
            f = 440 * 2 ** ((int(VOC[row[i]]) - 69) / 12); t = np.arange(int(sr * step * (j - i) * 1.15)) / sr; a = int(sr * step * i); out[a:a + len(t)] += sum(np.sin(2 * np.pi * f * h * t) / h ** 1.6 for h in range(1, 6)) * np.exp(-3.5 * t) * np.minimum(1, t * 200) * np.minimum(1, (t[-1] - t) * 200)
        i = j
    with wave.open(name, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((out / abs(out).max() * 26000).astype("<i2").tobytes())
if __name__ == "__main__":
    print(f"{len(TRAIN)} training tunes, {len(TEST)} for testing, {V} symbols"); res = {"real": measure([ids(t)[:L] for t in TEST])}; ex = {"real": ids(TEST[0])[:L]}
    torch.manual_seed(0); models = {"markov": Markov(), "lstm": LSTM(), "transformer": Transformer()}; fit(models["lstm"], 900); fit(models["transformer"], 900)
    for k, m in models.items(): rows = compose(m); b = bits(m); res[k] = dict(bits=b[0], late=b[1], **measure(rows)); ex[k] = rows[0]; play(rows[0], f"tune_{k}.wav")
    rows = gan(); res["gan"] = measure(rows); res["gan"]["repeat"] = None; ex["gan"] = rows[0]; play(sum(rows[:4], []), "tune_gan.wav")
    for k, v in res.items(): print(f"{k:12s}", "  ".join(f"{a} {'-' if b is None else format(b, '.3f')}" for a, b in v.items()))
    json.dump({"results": res, "examples": {k: [VOC[i] for i in v] for k, v in ex.items()}}, open("tune_models.json", "w"))
