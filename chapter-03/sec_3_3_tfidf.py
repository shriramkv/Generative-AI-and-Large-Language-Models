# Section 3.3: bag of words, TF-IDF, and a surprisingly strong classical classifier
import math
import re
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# --- Solved Example 3.3
docs = {"D1": "pump leaking oil pump stopped", "D2": "motor running hot pump running", "D3": "motor bearing noise"}
bags = {d: Counter(t.split()) for d, t in docs.items()}
vocab = sorted({w for b in bags.values() for w in b})
idf = {w: math.log(len(docs) / sum(w in b for b in bags.values())) for w in vocab}
vec = lambda bag: np.array([bag[w] * idf.get(w, 0) for w in vocab])
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
print("idf:", {w: round(v, 3) for w, v in idf.items()})
query = Counter("pump leaking".split())
print("query vector:", {w: round(float(x), 3) for w, x in zip(vocab, vec(query)) if x})
for d, b in bags.items():
    print(d, {w: round(float(x), 3) for w, x in zip(vocab, vec(b)) if x}, "score", round(cos(vec(query), vec(b)), 3))

# --- Who wrote this passage? Train on two books per author, test on a third
raw = open("gutenberg.txt", encoding="utf-8").read()
books = dict(zip(re.findall(r"^\[(.+?)\]", raw, re.M), re.split(r"^\[.+?\]", raw, flags=re.M)[1:]))
pick = {}
for title, text in books.items():
    for author in ("Austen", "Chesterton", "Shakespeare"):
        if author in title:
            pick.setdefault(author, []).append((title, text))
def passages(text, size=40):
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, len(w) - size, size)]
Xtr, ytr, Xte, yte = [], [], [], []
for author, bs in pick.items():
    print(author, "| train:", [t for t, _ in bs[:2]], "| test:", bs[2][0])
    for k, (_, text) in enumerate(bs[:3]):
        p = passages(text)[:400]
        X, y = (Xte, yte) if k == 2 else (Xtr, ytr)
        X += p; y += [author] * len(p)
print(len(Xtr), "training passages,", len(Xte), "test passages")
models = {"counts + naive Bayes": make_pipeline(CountVectorizer(), MultinomialNB()),
          "counts + logistic regression": make_pipeline(CountVectorizer(), LogisticRegression(max_iter=2000)),
          "TF-IDF + logistic regression": make_pipeline(TfidfVectorizer(sublinear_tf=True), LogisticRegression(max_iter=2000)),
          "TF-IDF, stop words removed": make_pipeline(TfidfVectorizer(sublinear_tf=True, stop_words="english"), LogisticRegression(max_iter=2000))}
for name, m in models.items():
    print(f"{name:32s} {m.fit(Xtr, ytr).score(Xte, yte):.1%}")
