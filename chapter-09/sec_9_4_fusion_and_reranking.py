"""Section 9.4: BM25 by hand, reciprocal rank fusion by hand, and a small late-interaction reranker."""
import math
import numpy as np
from rag_pipeline import kb, chunks, tokens, bm25, wl, E, hybrid_search

# --- 1. One BM25 score, step by step (Solved Example)
def bm25_term(tf, n_docs, df, length, avg, k1=1.5, b=0.75):
    idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)
    return idf, idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg))
for word, df in (("e-214", 1), ("compressor", 12)):
    idf, s = bm25_term(2, 56, df, 30, 30); print(f"{word:11s} idf {idf:.2f}  score with tf 2 {s:.2f}  with tf 10 {bm25_term(10, 56, df, 30, 30)[1]:.2f}")

# --- 2. Where the first correct document lands, method by method
def rank(order, gold):
    seen = list(dict.fromkeys(chunks[i]["doc"] for i in order)); return min((seen.index(g) + 1 for g in gold if g in seen), default=99)
def emb(q): v = np.asarray(wl.embed([q])[0], dtype="float32"); return v / np.linalg.norm(v)
pos = {id(c): i for i, c in enumerate(chunks)}
# late interaction: a vector for every token, best match per question token, rare tokens count more
def toks(t): return [w for w in tokens(t)]
cache = {}
def vec(w):
    if w not in cache: v = np.asarray(wl.embed([w])[0], dtype="float32"); cache[w] = v / (np.linalg.norm(v) + 1e-9)
    return cache[w]
D = [np.stack([vec(w) for w in dict.fromkeys(toks(c["text"]))]) for c in chunks]
df = {}
for c in chunks:
    for w in set(toks(c["text"])): df[w] = df.get(w, 0) + 1
idf = lambda w: math.log((len(chunks) + 1) / (df.get(w, 0) + 0.5))
def maxsim(q, i): return sum(idf(w) * float((D[i] @ vec(w)).max()) for w in dict.fromkeys(toks(q)))
rows = {n: [] for n in ("BM25", "Dense", "Hybrid", "Hybrid + rerank top 20")}
for q in kb["questions"]:
    hy = [pos[id(c)] for c in hybrid_search(q["q"])]
    top = sorted(hy[:20], key=lambda i: -maxsim(q["q"], i)) + hy[20:]
    for n, o in zip(rows, (np.argsort(-bm25.get_scores(tokens(q["q"]))), np.argsort(-(E @ emb(q["q"]))), hy, top)): rows[n].append(rank(o, q["gold"]))
for n, r in rows.items():
    r = np.array(r); print(f"{n:24s} hit at 1 {np.mean(r == 1):4.0%}  hit at 3 {np.mean(r <= 3):4.0%}  hit at 10 {np.mean(r <= 10):4.0%}  MRR {np.mean(1 / r):.2f}")
print("top 3 of BM25 or Dense:", f"{np.mean((np.array(rows['BM25']) <= 3) | (np.array(rows['Dense']) <= 3)):.0%}")
for q, *r in zip(kb["questions"], *rows.values()):
    if max(r) > 3: print("  ", r, q["q"])
# --- 3. Is the difference real? Paired bootstrap over questions
rng = np.random.default_rng(0)
def boot(a, b):
    d = (np.array(rows[a]) == 1).astype(float) - (np.array(rows[b]) == 1); s = d[rng.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), np.percentile(s, [2.5, 97.5])
for a, b in (("Dense", "BM25"), ("Dense", "Hybrid"), ("Hybrid + rerank top 20", "Hybrid")):
    m, ci = boot(a, b); print(f"hit at 1, {a} minus {b}: {m:+.1%}   95% interval {ci[0]:+.1%} to {ci[1]:+.1%}")
