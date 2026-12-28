# Section 3.2: n-gram language models, from three sentences to Shakespeare
import math
import random
import re
from collections import Counter, defaultdict

# --- Solved Examples 3.1 and 3.2: a bigram model on three service notes
notes = ["the pump is running", "the pump is leaking", "the valve is leaking"]
sents = [["<s>"] + n.split() + ["</s>"] for n in notes]
pair = Counter(p for s in sents for p in zip(s, s[1:]))
ctx = Counter(w for s in sents for w in s[:-1])
V = len({w for s in sents for w in s[1:]})
mle = lambda a, b: pair[a, b] / ctx[a]
add1 = lambda a, b: (pair[a, b] + 1) / (ctx[a] + V)
for name, f, note in (("MLE    ", mle, "the valve is running"), ("add-one", add1, "the valve is running"),
                      ("MLE    ", mle, "the valve is the pump"), ("add-one", add1, "the valve is the pump")):
    s = ["<s>"] + note.split() + ["</s>"]
    p = math.prod(f(a, b) for a, b in zip(s, s[1:]))
    ppl = p ** (-1 / (len(s) - 1)) if p else float("inf")
    print(f"{name} P({note}) = {p:.6f}  perplexity {ppl:.3f}   (V = {V})")

# --- Tiny Shakespeare: 90% for counting, 10% held out
tokens = re.findall(r"[a-z']+|[.,;:!?]", open("input.txt").read().lower())
cut = int(0.9 * len(tokens))
count = Counter(tokens[:cut])
vocab = {w for w, c in count.items() if c > 1} | {"<unk>"}      # rare words become <unk>
tokens = [w if w in vocab else "<unk>" for w in tokens]
train, test = tokens[:cut], tokens[cut:]
print(f"\n{len(train):,} training tokens, {len(test):,} test tokens, vocabulary {len(vocab):,}")

N = 5
grams = {n: Counter(zip(*(train[i:] for i in range(n)))) for n in range(1, N + 1)}

class AddK:
    def __init__(self, n, k):
        self.n, self.k, self.c = n, k, grams[n]
        self.h = Counter()
        for g, c in self.c.items():
            self.h[g[:-1]] += c
    def prob(self, h, w):
        return (self.c[h + (w,)] + self.k) / (self.h[h] + self.k * len(vocab))

class KneserNey:
    """Interpolated Kneser-Ney with one discount D for every order."""
    def __init__(self, n, D=0.75):
        self.n, self.D, self.level = n, D, []
        for m in range(1, n + 1):
            if m == n:
                c = grams[n]
            else:                                   # how many different words come before?
                c = Counter(g[1:] for g in grams[m + 1])
            total, kinds = Counter(), Counter()
            for g, x in c.items():
                total[g[:-1]] += x
                kinds[g[:-1]] += 1
            self.level.append((c, total, kinds))
    def prob(self, h, w):
        p = 1 / len(vocab)
        for m, (c, total, kinds) in enumerate(self.level):
            ctx = h[len(h) - m:] if m else ()
            if total[ctx]:
                p = max(c[ctx + (w,)] - self.D, 0) / total[ctx] + self.D * kinds[ctx] / total[ctx] * p
        return p

def perplexity(model, seq):
    n = model.n
    logs = [math.log(model.prob(tuple(seq[i - n + 1:i]), seq[i])) for i in range(N - 1, len(seq))]
    return math.exp(-sum(logs) / len(logs))

print("n  contexts seen in test  add-one  add-0.01  Kneser-Ney   train perplexity (add-0.01)")
for n in range(1, N + 1):
    seen = {g[:-1] for g in grams[n]}
    known = sum(tuple(test[i - n + 1:i]) in seen for i in range(N - 1, len(test))) / (len(test) - N + 1)
    kn = KneserNey(n)
    if n == 3:                                      # probabilities must sum to one
        for m in (kn, AddK(3, 1)):
            assert abs(sum(m.prob(("i", "am"), w) for w in vocab) - 1) < 1e-9
    print(f"{n}  {known:20.0%}  {perplexity(AddK(n, 1), test):8.0f} {perplexity(AddK(n, .01), test):8.0f}"
          f" {perplexity(kn, test):10.0f} {perplexity(AddK(n, .01), train):14.0f}")

# --- Generate text by sampling from raw counts
def generate(n, start, length=20, seed=1):
    rng, nxt, out = random.Random(seed), defaultdict(Counter), start.split()
    for g, c in grams[n].items():
        if g[-1] != "<unk>":
            nxt[g[:-1]][g[-1]] = c
    for _ in range(length):
        c = nxt[tuple(out[len(out) - n + 1:])]
        out.append(rng.choices(list(c), list(c.values()))[0] if c else ".")
    return " ".join(out)

for n in (1, 2, 3):
    print(f"\n{n}-gram: {generate(n, 'i pray you')}")
