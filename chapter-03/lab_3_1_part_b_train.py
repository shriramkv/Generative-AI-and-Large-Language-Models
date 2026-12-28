# Lab 3.1 Part B: train skip-gram vectors on 2.1 million words, then compare with counting
import re
import sys
import time
from collections import Counter
import numpy as np
import torch
from torch.nn.functional import logsigmoid
from sklearn.utils.extmath import randomized_svd
from scipy.sparse import coo_matrix

torch.set_num_threads(1)                                   # small updates run faster on one core
torch.manual_seed(0); rng = np.random.default_rng(0)
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
WINDOW, D, NEG, MIN_COUNT = 5, 100, 5, 10

# 1. Text to integers
words = re.findall(r"[a-z]+", open("gutenberg.txt", encoding="utf-8").read().lower())
count = Counter(words)
vocab = [w for w, c in count.most_common() if c >= MIN_COUNT]
index = {w: i for i, w in enumerate(vocab)}
corpus = np.array([index[w] for w in words if w in index])
freq = np.array([count[w] for w in vocab]) / len(corpus)
print(f"{len(words):,} words, vocabulary {len(vocab):,}")

# 2. Drop most copies of very frequent words, then collect (centre, context) pairs
def pairs():
    keep = np.minimum(1, np.sqrt(1e-4 / freq))               # Word2Vec's subsampling rule, t = 1e-4
    seq = corpus[rng.random(len(corpus)) < keep[corpus]]
    reach = rng.integers(1, WINDOW + 1, len(seq))            # nearer words are sampled more often
    centre, context = [], []
    for d in range(1, WINDOW + 1):
        ok = reach[:-d] >= d
        centre += [seq[:-d][ok]]; context += [seq[d:][ok]]
        ok = reach[d:] >= d
        centre += [seq[d:][ok]]; context += [seq[:-d][ok]]
    c, o = np.concatenate(centre), np.concatenate(context)
    mix = rng.permutation(len(c))
    return torch.from_numpy(c[mix]), torch.from_numpy(o[mix])

# 3. Two vectors per word: V when it is the centre, U when it is the context
V = torch.nn.Embedding(len(vocab), D); U = torch.nn.Embedding(len(vocab), D)
torch.nn.init.uniform_(V.weight, -0.5 / D, 0.5 / D); torch.nn.init.zeros_(U.weight)
opt = torch.optim.Adam([*V.parameters(), *U.parameters()], 2e-3)
noise = torch.from_numpy(freq ** 0.75)                       # negatives follow count^(3/4)
start = time.time()
for epoch in range(EPOCHS):
    c, o = pairs(); total = 0
    negatives = torch.multinomial(noise, (len(c) // 4096 + 1) * 4096 * NEG, replacement=True).view(-1, 4096, NEG)
    for k, (ci, oi) in enumerate(zip(c.split(4096), o.split(4096))):
        v = V(ci)
        good = (v * U(oi)).sum(1)
        bad = (U(negatives[k, :len(ci)]) @ v[:, :, None])[..., 0]
        loss = -(logsigmoid(good) + logsigmoid(-bad).sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); total += loss.item()
    print(f"epoch {epoch + 1}: {len(c):,} pairs, loss {total / (k + 1):.3f} ({time.time() - start:.0f} s)", flush=True)
sgns = V.weight.detach().numpy()

# 4. The counting route: positive pointwise mutual information, then SVD
r, s, x = [], [], []
for d in range(1, WINDOW + 1):
    r += [corpus[:-d], corpus[d:]]; s += [corpus[d:], corpus[:-d]]; x += [np.full(2 * (len(corpus) - d), 1.0)]
m = coo_matrix((np.concatenate(x), (np.concatenate(r), np.concatenate(s))), shape=(len(vocab),) * 2).tocsr().tocoo()
row, col = np.asarray(m.sum(1)).ravel(), np.asarray(m.sum(0)).ravel()
pmi = np.log(m.data * m.data.sum() / (row[m.row] * col[m.col]))
ppmi = coo_matrix((np.maximum(pmi, 0), (m.row, m.col)), shape=m.shape).tocsr()
A, S, _ = randomized_svd(ppmi, D, random_state=0)
svd = A * np.sqrt(S)

# 5. Look at the neighbours
def nearest(M, w, k=5):
    N = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    return [vocab[i] for i in np.argsort(-(N @ N[index[w]])) if vocab[i] != w][:k]
for w in ("king", "daughter", "sea", "bread", "seven", "angry", "london", "horse"):
    print(f"{w:9s} skip-gram: {', '.join(nearest(sgns, w)):52s} PPMI + SVD: {', '.join(nearest(svd, w))}")
np.savez_compressed("vectors.npz", vocab=np.array(vocab[:5000]), sgns=sgns[:5000], svd=svd[:5000].astype("float32"))
