"""Capstone A: chooses the limit for "I do not know" on one half of the questions, measures on the other half, and asks whether hybrid search is really better.
    python evaluate.py"""
import json, math, random
import numpy as np
from assistant import Assistant, HERE
from hybrid_rag_experiment import QUESTIONS, tok, rrf_fuse
UNKNOWN = ["Can I bring my dog to the office?", "Who won the cricket match yesterday?", "What is the dress code on Fridays?", "How do I book the badminton court?", "Is there a canteen on Saturdays?", "What is the share price of the company?", "Do we get free parking?", "Can I have a second monitor at my desk?", "Who is the chief executive?",
           "How many days off do I get when I marry?", "What does the company pay for a gym membership?", "How long is paternity leave?", "Can I take a loan from the company?", "What is the penalty for coming late?", "Is overtime paid double on Sundays?", "Which form do I need for a parking permit?", "How many holidays are there in October?", "May I use my own laptop charger?",
           "Is there a bonus for learning Tamil?", "Where is the first aid box?"]                                                              # several of these are close to a real policy on purpose
a = Assistant(limit=0.); known = [(q, g) for q, g, _ in QUESTIONS]; r = random.Random(1); r.shuffle(known); u = UNKNOWN[:]; r.shuffle(u); dev, test = (known[:17], u[:10]), (known[17:], u[10:]); out = {}
def run(limit, part):
    k, n = part; a.limit = limit; A = [(a.ask(q), g) for q, g in k]; B = [a.ask(q) for q in n]
    return dict(right=sum(x["known"] and x["sources"][0] == g for x, g in A) / len(A), wrong=sum(x["known"] and x["sources"][0] != g for x, g in A) / len(A), silent=sum(not x["known"] for x, _ in A) / len(A), honest=sum(not x["known"] for x in B) / len(B))
grid = [round(x, 2) for x in np.arange(0, .81, .02)]; out["curve"] = {str(l): run(l, dev) for l in grid}
best = max(grid, key=lambda l: (out["curve"][str(l)]["right"] + out["curve"][str(l)]["honest"], -l)); json.dump({"limit": best}, open(HERE / "limit.json", "w")); out["limit"] = best
out["dev"], out["test, no limit"], out["test, with limit"] = run(best, dev), run(0, test), run(best, test)
print("limit chosen on the first half:", best); [print(f"{k:18s}", {x: f"{y:.0%}" for x, y in out[k].items()}) for k in ("dev", "test, no limit", "test, with limit")]
a.limit = best; out["fooled"] = [q for q in u[10:] if a.ask(q)["known"]]; out["refused"] = [q for q, g in known[17:] if not a.ask(q)["known"]]; print("answered although unknown:", out["fooled"]); print("refused although known:", out["refused"])
# is one retriever better than another? 34 paired questions
def first(q, how):
    may = [i for i, x in enumerate(a.role) if x is None]; s = a.emb @ a._vec([q])[0]; b = a.bm.get_scores(tok(q)); d, l = sorted(may, key=lambda i: -s[i]), sorted(may, key=lambda i: -b[i]); return a.ids[{"dense": d, "lexical": l, "hybrid": rrf_fuse(d, l)}[how][0]]
H = {h: [first(q, h) == g for q, g, _ in QUESTIONS] for h in ("dense", "lexical", "hybrid")}
def sign(x, y): w, l = sum(p and not q for p, q in zip(x, y)), sum(q and not p for p, q in zip(x, y)); n = w + l; return w, l, min(1., 2 * sum(math.comb(n, i) for i in range(max(w, l), n + 1)) / 2 ** n) if n else 1.
out["hits"] = {h: sum(v) for h, v in H.items()}; out["pairs"] = {f"{x} against {y}": sign(H[x], H[y]) for x, y in (("dense", "hybrid"), ("dense", "lexical"), ("hybrid", "lexical"))}; print("right at rank 1 of 34:", out["hits"], "\nonly the first right, only the second right, p:", out["pairs"])
json.dump(out, open(HERE / "evaluation.json", "w"), indent=1)
