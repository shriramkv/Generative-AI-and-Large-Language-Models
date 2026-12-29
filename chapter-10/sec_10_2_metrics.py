"""Section 10.2: BLEU, ROUGE and FID by hand; then, do word-matching metrics prefer the right answer? pip install sacrebleu wordllama. Seconds."""
import json, math, re, unicodedata
from collections import Counter
import numpy as np

def words(t): return re.findall(r"[^\s.,!?;:]+(?:[.,]\d+)?", t.lower())
def grams(w, n): return Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
def bleu(ref, cand, N=4, smooth=False):
    r, c = words(ref), words(cand); logs = 0
    for n in range(1, N + 1):
        g, h = grams(c, n), grams(r, n); hit, tot = sum(min(k, h[x]) for x, k in g.items()), max(1, sum(g.values()))
        if smooth and n > 1: hit, tot = hit + 1, tot + 1
        if hit == 0: return 0.0
        logs += math.log(hit / tot) / N
    return min(1, math.exp(1 - len(r) / len(c))) * math.exp(logs)
def rouge_l(ref, cand):
    r, c = words(ref), words(cand); L = [[0] * (len(c) + 1) for _ in range(len(r) + 1)]
    for i, a in enumerate(r):
        for j, b in enumerate(c): L[i + 1][j + 1] = L[i][j] + 1 if a == b else max(L[i][j + 1], L[i + 1][j])
    l = L[-1][-1]; return 0.0 if l == 0 else 2 * (l / len(r)) * (l / len(c)) / (l / len(r) + l / len(c))
def chrf(ref, cand, N=6, beta=2):
    r, c = re.sub(r"\s", "", ref), re.sub(r"\s", "", cand); f = []
    for n in range(1, N + 1):
        g, h = grams(c, n), grams(r, n)
        if not g or not h: continue
        hit = sum(min(k, h[x]) for x, k in g.items()); p, q = hit / sum(g.values()), hit / sum(h.values()); f.append((p, q))
    p, q = np.mean(f, 0); return 0.0 if p + q == 0 else (1 + beta ** 2) * p * q / (beta ** 2 * p + q)

if __name__ == "__main__":
    ref, cand = "the oil filter must be changed every month", "the oil filter must be replaced every month"
    print("worked example:", [f"{sum((grams(words(cand), n) & grams(words(ref), n)).values())}/{len(words(cand)) - n + 1}" for n in (1, 2, 3, 4)], f"BLEU-4 {bleu(ref, cand):.3f}  ROUGE-L {rouge_l(ref, cand):.3f}")
    rows = [r for r in map(json.loads, open("tamil_bank.jsonl", encoding="utf-8")) if r["paraphrase"]]
    from wordllama import WordLlama
    wl = WordLlama.load(); tok = lambda t: (lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9))(np.asarray([wl.embed([w])[0] for w in words(t)]))
    def greedy(ref, cand):                                     # the matching rule of BERTScore, with small static vectors
        s = tok(ref) @ tok(cand).T; p, r = s.max(0).mean(), s.max(1).mean(); return 2 * p * r / (p + r)
    print(f"\n{len(rows)} questions with a reference, a correct paraphrase and a wrong near-copy")
    out = {}
    for lang, a, b, c in (("English", "en_reference", "en_paraphrase", "en_near_miss"), ("Tamil", "reference", "paraphrase", "near_miss")):
        for name, f in (("BLEU-4 (smoothed)", lambda r, x: bleu(r, x, smooth=True)), ("ROUGE-L", rouge_l), ("chrF", chrf)) + ((("Embedding match", greedy),) if lang == "English" else ()):
            g, w = [f(r[a], r[b]) for r in rows], [f(r[a], r[c]) for r in rows]
            print(f"{lang:8s} {name:18s} correct paraphrase {np.mean(g):.2f}   wrong near-copy {np.mean(w):.2f}   ranks the correct answer higher {sum(x > y for x, y in zip(g, w))} of {len(rows)}"); out[f"{lang} {name}"] = (np.mean(g), np.mean(w))
    from harness import passes
    print("must-contain check   :", f"accepts {sum(passes(r, r['paraphrase']) for r in rows)} correct paraphrases, {sum(passes(r, r['near_miss']) for r in rows)} wrong near-copies")
    json.dump({k: [float(x) for x in v] for k, v in out.items()}, open("metrics.json", "w"))
    # Tamil joins endings to words, so whole-word matching sees different words
    a, b = "கிளை மேலாளரிடம் கொடுங்கள்", "கிளை மேலாளருக்குக் கொடுங்கள்"; print("\none changed ending:", f"BLEU-1 {bleu(a, b, 1):.2f}  chrF {chrf(a, b):.2f}")
    # --- Frechet distance needs many samples: both sets come from the SAME distribution, so the truth is 0
    rng = np.random.default_rng(0); d = 64
    def frechet(x, y):
        m, n, A, B = x.mean(0), y.mean(0), np.cov(x.T), np.cov(y.T); ev = np.linalg.eigvals(A @ B).real.clip(0); return ((m - n) ** 2).sum() + np.trace(A) + np.trace(B) - 2 * np.sqrt(ev).sum()
    print("Frechet distance between two samples of the same distribution:", {n: round(float(np.mean([frechet(rng.normal(size=(n, d)), rng.normal(size=(n, d))) for _ in range(5)])), 2) for n in (100, 300, 1000, 10000)})
