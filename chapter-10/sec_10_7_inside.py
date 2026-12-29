"""Section 10.7: where does the small model keep a fact? Activation patching, a linear probe, and a sparse autoencoder on toy data.
Run facts.py first. Needs torch. About 2 minutes."""
import json
import torch, torch.nn.functional as F
from facts import *

m = load("plain"); torch.manual_seed(0); G = [p for p in people if p["group"] == "often"]
pairs = [(a, b) for a, b in zip(G[:200], G[200:]) if a["city"] != b["city"] and a["name"][0] != b["name"][0] and a["name"][1] != b["name"][1]]
row = lambda p: [ID[w] for w in prompt(p["name"])] + [ID["in"]]
A, B = (torch.tensor([row(x) for x in side]) for side in zip(*pairs)); ca, cb = (torch.tensor([ID[x["city"]] for x in side]) for side in zip(*pairs))
# --- 1. Patching: run the question about person A, but swap in one hidden state from the question about person B
with torch.no_grad():
    _, seen = m(B, keep=True); L, T = len(seen), A.shape[1]; heat = [[0.0] * T for _ in range(L)]
    for l in range(L):
        for t in range(T):
            def edit(i, x):
                if i == l: x = x.clone(); x[:, t] = seen[l][:, t]
                return x
            heat[l][t] = (m(A, edit=edit)[:, -1].argmax(-1) == cb).float().mean().item()
    both = []
    for l in range(L):
        def edit(i, x):
            if i == l: x = x.clone(); x[:, 2:4] = seen[l][:, 2:4]
            return x
        both.append((m(A, edit=edit)[:, -1].argmax(-1) == cb).float().mean().item())
print(f"{len(pairs)} pairs. Share of answers that switch to person B's city, by layer (rows) and position (columns)")
print("        " + " ".join(f"{w:>7s}" for w in ["where", "was", "FIRST", "LAST", "born", "?", ":", "in"]) + "   both names")
for l in range(L): print(f"before {l + 1}" if l < L - 1 else "at end  ", " ".join(f"{v:7.0%}" for v in heat[l]), f"{both[l]:9.0%}")
json.dump({"heat": heat, "both": both}, open("patching.json", "w"))

# --- 2. A probe: can the city be read off with a linear layer? And is it used?
P = [p for p in people if p["group"] in ("often", "sometimes")]; X = torch.tensor([row(p) for p in P]); y = torch.tensor([CITY.index(p["city"]) for p in P])
with torch.no_grad(): _, H = m(X, keep=True)
idx = torch.randperm(len(P)); tr, te = idx[:600], idx[600:]
def probe(h, y):
    h = (h - h[tr].mean(0)) / (h[tr].std(0) + 1e-6); lin = torch.nn.Linear(h.shape[1], len(CITY)); o = torch.optim.AdamW(lin.parameters(), 1e-2, weight_decay=0.1)
    for _ in range(300): o.zero_grad(); F.cross_entropy(lin(h[tr]), y[tr]).backward(); o.step()
    return (lin(h[te]).argmax(1) == y[te]).float().mean().item()
shuffled = y[torch.randperm(len(y))]
for pos, name in ((3, "surname"), (7, "last word")): print(f"probe at the {name:9s}:", "  ".join(f"layer {l}: {probe(H[l][:, pos], y):.0%}" for l in range(L)), f"  shuffled labels: {probe(H[-1][:, pos], shuffled):.0%}")

# --- 3. Superposition: 40 rare features squeezed into 20 dimensions, then recovered with a sparse autoencoder
g = torch.Generator().manual_seed(0); K, D = 40, 20
true = F.normalize(torch.randn(K, D, generator=g), dim=1)
def batch(n): return (torch.rand(n, K, generator=g) < 0.03).float() * (0.5 + torch.rand(n, K, generator=g))
W = torch.nn.Parameter(F.normalize(torch.randn(80, D, generator=g), dim=1)); E = torch.nn.Parameter(W.detach().clone()); b = torch.nn.Parameter(torch.zeros(80)); o = torch.optim.Adam([W, E, b], 3e-3)
for s in range(8000):
    x = batch(512) @ true; f = F.relu(x @ E.T + b); r = f @ F.normalize(W, dim=1); loss = ((r - x) ** 2).sum(1).mean() + 0.1 * f.sum(1).mean(); o.zero_grad(); loss.backward(); o.step()
with torch.no_grad():
    best = (F.normalize(W, dim=1) @ true.T).max(0).values; axes = true.abs().max(1).values
    f0 = batch(20000); x = f0 @ true; act = F.relu(x @ E.T + b)
    neuron = (f0 > 0).float().T @ (x.abs() > 0.4).float(); used = (neuron / (x.abs() > 0.4).float().sum(0) > 0.05).sum(0).float().mean()
print(f"\nsparse autoencoder: {int((best > 0.95).sum())} of {K} hidden features recovered (cosine above 0.95); best match among the {D} raw axes averages {axes.mean():.2f}")
print(f"each raw axis responds to {used:.0f} different features on average; an input switches on {f0.gt(0).sum(1).float().mean():.1f} features and {act.gt(0.05).sum(1).float().mean():.1f} autoencoder units")
