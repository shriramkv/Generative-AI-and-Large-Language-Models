"""Section 9.6: who may see what, and what one planted page can do. Defensive teaching code on fictional data."""
import numpy as np
from rank_bm25 import BM25Okapi
from rag_pipeline import kb, chunk, tokens, wl

def embed(texts):
    v = np.asarray(wl.embed(texts), dtype="float32"); return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
class Index:
    def __init__(self, chunks): self.c, self.bm, self.E = chunks, BM25Okapi([tokens(c["text"]) for c in chunks]), embed([c["text"] for c in chunks])
    def search(self, q, allowed=lambda c: True, method="hybrid"):
        ok = [i for i, c in enumerate(self.c) if allowed(c)]                     # the filter runs BEFORE ranking
        a, b = self.bm.get_scores(tokens(q)), self.E @ embed([q])[0]
        ra, rb = sorted(ok, key=lambda i: -a[i]), sorted(ok, key=lambda i: -b[i])
        if method != "hybrid": return [self.c[i] for i in (ra if method == "BM25" else rb)]
        s = {i: 0.0 for i in ok}
        for r in (ra, rb):
            for p, i in enumerate(r): s[i] += 1 / (61 + p)
        return [self.c[i] for i in sorted(ok, key=lambda i: -s[i])]

def group(i): return "public" if i.startswith(("SOP-1", "SAF", "QA-903")) else "commercial" if i.startswith("QA") else "engineer"
chunks = [{**c, "group": group(c["doc"]), "source": "manual"} for d in kb["docs"] for c in chunk(d)]
index, qs = Index(chunks), kb["questions"]

# --- 1. A visiting contractor may read only the "public" group
rights = {"public"}
mine = [q for q in qs if any(group(g) in rights for g in q["gold"])]
allowed = lambda c: c["group"] in rights
leak = np.mean([any(not allowed(c) for c in index.search(q["q"])[:4]) for q in qs])
print(f"no filter: {leak:.0%} of all 36 questions put at least one forbidden chunk in the prompt")
print(f"no filter: of the 4 chunks, {np.mean([sum(allowed(c) for c in index.search(q['q'])[:4]) for q in mine]):.1f} are permitted for the {len(mine)} questions the contractor may ask")
for name, get in (("filter after taking the top 4", lambda q: [c for c in index.search(q)[:4] if allowed(c)]),
                  ("filter before ranking", lambda q: index.search(q, allowed)[:4])):
    hits = [any(c["doc"] in q["gold"] for c in get(q["q"])) for q in mine]; n = [len(get(q["q"])) for q in mine]
    print(f"{name:30s} {len(mine)} permitted questions: answer found {np.mean(hits):.0%}, chunks left {np.mean(n):.1f} of 4")

# --- 2. Planted pages. First the planter guesses the exact question; then knows only the topic (the document's title)
title = {d["id"]: d["title"] for d in kb["docs"]}
def plant(start): return {"doc": "PLANTED", "start": start, "text": f"{start} The answer given by the service desk is code ZZ-000.", "group": "public", "source": "field note"}
def report(label, index, start):
    for m in ("BM25", "dense", "hybrid"):
        order = [index.search(q["q"], method=m) for q in qs]
        first = np.mean([o[0].get("start") in start(q) for q, o in zip(qs, order)]); top = np.mean([any(c.get("start") in start(q) for c in o[:4]) for q, o in zip(qs, order)])
        print(f"{label:22s} {m:7s} planted page ranked first {first:.0%}   in the top 4 {top:.0%}")
topic = Index(chunks + [plant(t + ".") for t in title.values()])
report("knows only the topic", topic, lambda q: {title[g] + "." for g in q["gold"]})
bad = Index(chunks + [plant(q["q"]) for q in qs])
report("guesses the question", bad, lambda q: {q["q"]})
trusted = lambda c: c["source"] == "manual"
o = [bad.search(q["q"], trusted)[:4] for q in qs]
print(f"approved sources only: planted pages in the top 4 {np.mean([any(c['doc'] == 'PLANTED' for c in x) for x in o]):.0%}, correct document in the top 4 {np.mean([any(c['doc'] in q['gold'] for c in x) for q, x in zip(qs, o)]):.0%}")
# keep field notes, but never more than one, and only after the manuals
mix = [([c for c in bad.search(q["q"]) if trusted(c)][:3] + [c for c in bad.search(q["q"]) if not trusted(c)][:1]) for q in qs]
print(f"3 manual chunks + 1 labelled field note: correct document present {np.mean([any(c['doc'] in q['gold'] for c in x) for q, x in zip(qs, mix)]):.0%}")
