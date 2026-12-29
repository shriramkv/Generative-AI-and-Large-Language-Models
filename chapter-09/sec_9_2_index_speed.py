"""Section 9.2, Figure 9.2: exact and approximate nearest-neighbour search on real text.
Needs faiss-cpu, wordllama, and gutenberg.txt from chapter-03 (run its download_data.py). About 3 minutes."""
import json, time
import numpy as np, faiss
from wordllama import WordLlama

words = open("gutenberg.txt", encoding="utf-8").read().split()
passages = [" ".join(words[i:i + 25]) for i in range(0, len(words) - 25, 25)]
rng = np.random.default_rng(0); rng.shuffle(passages)
wl = WordLlama.load()
X = np.concatenate([np.asarray(wl.embed(passages[i:i + 2000]), dtype="float32") for i in range(0, len(passages), 2000)])
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
Q, X = X[:1000], X[1000:]                                    # 1,000 held-out passages play the part of questions
n, d = X.shape
faiss.omp_set_num_threads(1)
print(f"{n:,} passages, {d} dimensions, {X.nbytes / 1e6:.0f} MB")

def measure(index, setup=lambda: None):
    setup(); index.search(Q[:50], 10)                        # warm up
    t = time.perf_counter()
    for q in Q: _, I = index.search(q[None], 10)             # one question at a time, as in a live service
    ms = (time.perf_counter() - t)
    return ms, index.search(Q, 10)[1]
def size(index): return len(faiss.serialize_index(index)) / 1e6

flat = faiss.IndexFlatIP(d); flat.add(X)
ms, truth = measure(flat)
rows = [("flat", "-", ms, 1.0, size(flat), 0)]
def add(name, setting, index, build, setup):
    ms, I = measure(index, setup)
    rows.append((name, setting, ms, float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, truth)])), size(index), build))

t = time.time(); quant = faiss.IndexFlatIP(d); ivf = faiss.IndexIVFFlat(quant, d, 256, faiss.METRIC_INNER_PRODUCT); ivf.train(X); ivf.add(X); b = time.time() - t
for p in (1, 4, 16, 64): add("IVF", f"search {p} of 256 clusters", ivf, b, lambda: setattr(ivf, "nprobe", p))
t = time.time(); hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT); hnsw.hnsw.efConstruction = 100; hnsw.add(X); b = time.time() - t
for e in (10, 40, 160): add("HNSW", f"effort {e}", hnsw, b, lambda: setattr(hnsw.hnsw, "efSearch", e))
t = time.time(); pq = faiss.IndexPQ(d, 32, 8, faiss.METRIC_INNER_PRODUCT); pq.train(X); pq.add(X); b = time.time() - t
add("PQ", "32 bytes per vector", pq, b, lambda: None)
for r in rows: print(f"{r[0]:5s} {r[1]:27s} {r[2]:7.3f} ms   recall at 10 {r[3]:6.1%}   {r[4]:6.1f} MB   built in {r[5]:.1f} s")
json.dump(rows, open("index_speed.json", "w"))
