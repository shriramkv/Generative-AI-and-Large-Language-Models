"""Section 6.1, Solved Examples 6.1 and 6.2: BPE and WordPiece by hand, on a ten-pump corpus."""
from collections import Counter

corpus = {"pump": 5, "pumps": 2, "jump": 3, "ox": 2}
words = {w: list(w) for w in corpus}

def pair_counts():
    c = Counter()
    for w, n in corpus.items():
        for pair in zip(words[w], words[w][1:]):
            c[pair] += n
    return c

def apply_merge(symbols, pair):
    out, i = [], 0
    while i < len(symbols):
        if tuple(symbols[i:i + 2]) == pair:
            out.append(symbols[i] + symbols[i + 1]); i += 2
        else:
            out.append(symbols[i]); i += 1
    return out

single = Counter()
for w, n in corpus.items():
    for ch in w:
        single[ch] += n
print("letters:", dict(single))
print("WordPiece scores:", {a + b: round(n / (single[a] * single[b]), 3) for (a, b), n in pair_counts().items()})

merges = []
for step in range(1, 5):
    counts = pair_counts()
    pair, n = counts.most_common(1)[0]
    print(f"step {step}: {dict((a + '+' + b, k) for (a, b), k in counts.most_common())} -> merge {pair}")
    merges.append(pair)
    for w in words:
        words[w] = apply_merge(words[w], pair)
print("after four merges:", words)

for new in ("jumps", "bump"):
    s = list(new)
    for pair in merges:
        s = apply_merge(s, pair)
    print(new, "->", s)
