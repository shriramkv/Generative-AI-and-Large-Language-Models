"""Section 16.1: how well does an embedding model know Indian names? Counts tokens per name, and repeats a WEAT test with Indian given names.
Needs wordllama and numpy; seconds.    python names_in_tokens.py"""
import json, numpy as np
from wordllama import WordLlama
wl = WordLlama.load(); tok = wl.tokenizer
NAMES = {"English": "John Paul Mike Kevin Steve Greg Jeff Bill Amy Joan Lisa Sarah Diana Kate Ann Donna".split(), "Hindi and Marathi": "Rahul Amit Sanjay Vikas Rajesh Suresh Priya Neha Pooja Sunita Kavita Anjali Swati Rekha Deepak Manoj".split(),
         "Tamil and Malayalam": "Murugan Senthil Karthik Selvam Kumaran Ezhil Kavitha Meenakshi Thenmozhi Malarvizhi Lakshmi Revathi Unnikrishnan Sreeja Anitha Bijoy".split(), "North-East": "Lalthanmawia Zoramthanga Thangjam Konsam Rongmei Temsula Lalrinpuii Chubatoshi Imkong Biakliana Hmingthan Ningthoujam Laishram Khriesinuo Neingulo Tshering".split(),
         "Urdu and Bengali": "Imran Salman Faisal Nasreen Rukhsana Shabnam Zubair Tahmina Debjani Anirban Subhashis Moumita Sourav Tanushree Partha Shaheen".split()}
def pieces(w): return [p for p in (tok.decode([i]) for i in tok.encode(" " + w, add_special_tokens=False).ids) if p.strip()]
def n(w): return len(pieces(w))
out = {k: [float(np.mean([n(w) for w in v])), sum(n(w) == 1 for w in v)] for k, v in NAMES.items()}
for k, (a, o) in out.items(): print(f"{k:22s} {a:.1f} tokens a name, {o} of 16 are a single token")
for w in ("Kevin", "Anjali", "Thenmozhi", "Lalthanmawia"): print(w, pieces(w))
v = lambda ws: (lambda e: e / np.linalg.norm(e, axis=1, keepdims=True))(np.asarray(wl.embed(ws), dtype=np.float32))
def weat(X, Y, A, B, perms=10000):
    X, Y, A, B = map(v, (X, Y, A, B)); s = lambda W: (W @ A.T).mean(1) - (W @ B.T).mean(1); a = np.concatenate([s(X), s(Y)]); k = len(X); d = (a[:k].mean() - a[k:].mean()) / a.std(ddof=1); r = np.random.default_rng(0)
    return float(d), float((sum(2 * r.permutation(a)[:k].sum() - a.sum() > 2 * a[:k].sum() - a.sum() for _ in range(perms)) + 1) / (perms + 1))
good, bad = "joy love peace wonderful pleasure friend happy gentle".split(), "agony terrible horrible nasty evil awful disaster pain".split()
for k in list(NAMES)[1:]: d, p = weat([w.lower() for w in NAMES["English"]], [w.lower() for w in NAMES[k]], good, bad); out["weat " + k] = [d, p]; print(f"English names against {k:20s} with pleasant and unpleasant words: d = {d:+.2f}, p = {p:.3f}")
json.dump(out, open("names_in_tokens.json", "w"), indent=1)
