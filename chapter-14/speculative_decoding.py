"""Section 14.2: speculative decoding with the MiniGPT of Chapter 5 as the large model and a table of character counts as the draft.
    python speculative_decoding.py        # under 2 minutes on a 2-core CPU; writes speculative_decoding.json"""
import collections, json, time
import torch, torch.nn.functional as F
torch.set_num_threads(2)
exec(open("mini_gpt.py").read().split("# ---------------- 6. Training")[0])
big = MiniGPT(); big.load_state_dict(torch.load("minigpt.pt")); big.eval(); TEMP = 0.8

class Draft:
    """Guesses the next character from the last n characters, using counts from the training text only."""
    def __init__(self, n=4):
        self.n, s = n, train_data.tolist(); self.c = [collections.defaultdict(lambda: [0.0] * vocab_size) for _ in range(n + 1)]
        for i in range(n, len(s)):
            for k in range(n + 1): self.c[k][tuple(s[i - k:i])][s[i]] += 1
        self.memo = {}
    def probs(self, ctx):
        key = tuple(ctx[-self.n:])
        if key not in self.memo:
            p = torch.ones(vocab_size) / vocab_size
            for k in range(self.n + 1):
                c = self.c[k].get(key[len(key) - k:])
                if c: c = torch.tensor(c); m = c.sum(); lam = m / (m + 2 * (c > 0).sum()); p = lam * c / m + (1 - lam) * p
            self.memo[key] = p
        return self.memo[key]

@torch.no_grad()
def big_probs(ids): return F.softmax(big(torch.tensor([ids[-block_size:]]))[0][0] / TEMP, dim=-1)

def speculate(ids, draft, k, g):
    """One round: k guesses from the draft, one pass of the big model, then the acceptance rule. Returns the new characters."""
    guess, q = [], []
    for _ in range(k): p = draft.probs(ids + guess); q.append(p); guess.append(int(torch.multinomial(p, 1, generator=g)))
    P = big_probs(ids + guess)[-(k + 1):]                                     # the big model's opinion at all k + 1 positions (in long texts the 64-character window then starts up to k characters later)
    for i, x in enumerate(guess):
        if torch.rand(1, generator=g).item() > P[i, x] / q[i][x]:             # reject: draw from what the draft had left out
            rest = (P[i] - q[i]).clamp(min=0); return guess[:i] + [int(torch.multinomial(rest / rest.sum(), 1, generator=g))]
    return guess + [int(torch.multinomial(P[k], 1, generator=g))]             # all accepted: one more character for free

if __name__ == "__main__":
    d = Draft(); start = encode("ROMEO:\nWhat light is this, and what a noble man is he that speaks\n")[-60:]; out = {}; N = 1500
    for _ in range(300): big_probs(start)                                    # warm up before timing
    g = torch.Generator().manual_seed(0); ids = list(start); t0 = time.time()
    for _ in range(N): ids.append(int(torch.multinomial(big_probs(ids)[-1], 1, generator=g)))
    base = time.time() - t0; print(f"plain decoding: {N} characters, {N} passes, {base:.1f} s"); out["plain_s"] = base
    for k in (1, 2, 3, 4, 6, 8):
        g = torch.Generator().manual_seed(1); ids = list(start); passes = 0; ok = tried = 0; t0 = time.time()
        while len(ids) - len(start) < N:
            new = speculate(ids, d, k, g); ids += new; passes += 1; ok += len(new) - 1; tried += min(len(new), k)
        n, s, a = len(ids) - len(start), time.time() - t0, ok / tried; theory = (1 - a ** (k + 1)) / (1 - a)
        out[k] = dict(accept=a, per_pass=n / passes, theory=theory, speedup=(base / N) / (s / n)); print(f"k = {k}: guesses accepted {a:.0%}   characters per pass {n / passes:.2f} (formula {theory:.2f})   time speed-up {out[k]['speedup']:.2f}", flush=True)
    # is the output still that of the big model? compare the first character over many rounds with the exact probabilities
    ctx = start[-20:]; exact = big_probs(ctx)[-1]; n = 20000; tv = lambda c: 0.5 * (c / n - exact).abs().sum().item(); a, b = [], []
    for seed in range(4):
        g = torch.Generator().manual_seed(10 + seed); c = torch.zeros(vocab_size)
        for _ in range(n): c[speculate(ctx, d, 2, g)[0]] += 1
        a.append(tv(c)); b.append(tv(torch.zeros(vocab_size).scatter_add_(0, torch.multinomial(exact, n, True, generator=g), torch.ones(n))))
    out["tv"] = [sum(a) / 4, sum(b) / 4, tv(d.probs(ctx) * n)]; print(f"distance from the big model's probabilities (average of 4 x 20,000 draws): speculative {out['tv'][0]:.3f}, plain sampling {out['tv'][1]:.3f}, draft alone {out['tv'][2]:.3f}")
    json.dump(out, open("speculative_decoding.json", "w"))
