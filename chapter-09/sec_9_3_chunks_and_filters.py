"""Section 9.3: chunking long manuals, and filtering on metadata. Needs rank_bm25, wordllama. Seconds."""
import re
import numpy as np
from rank_bm25 import BM25Okapi
from rag_pipeline import kb, tokens, wl

docs = {d["id"]: d for d in kb["docs"]}
def embed(texts):
    v = np.asarray(wl.embed(texts), dtype="float32"); return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
def ranking(texts, q, mask=None, dense_only=False):
    """Hybrid (or dense) order of the texts for one question; mask keeps only allowed entries."""
    key = tuple(texts)
    if key not in ranking.cache: ranking.cache[key] = (BM25Okapi([tokens(t) for t in texts]), embed(texts))
    bm, E = ranking.cache[key]
    a, b = bm.get_scores(tokens(q)), E @ embed([q])[0]
    if mask is not None: a, b = np.where(mask, a, -1e9), np.where(mask, b, -1e9)
    s = np.zeros(len(texts))
    for r in ((np.argsort(-b),) if dense_only else (np.argsort(-a), np.argsort(-b))):
        for p, i in enumerate(r): s[i] += 1 / (61 + p)
    order = np.argsort(-s)
    return [i for i in order if mask is None or mask[i]]
ranking.cache = {}

# --- 1. Six long manuals, made by joining related documents, with a fixed 250-word budget for the prompt
manual = {"SOP-1": "pump", "SPEC-3": "pump", "TRB-2": "pump faults", "SOP-4": "compressor", "SPEC-6": "compressor", "TRB-5": "compressor faults",
          "VFD": "drive", "SAF": "safety and service", "QA": "safety and service"}
group = lambda i: next(v for k, v in manual.items() if i.startswith(k))
words = {}                                                     # manual -> list of (word, source document)
for i, d in docs.items():
    words.setdefault(group(i), []).extend((w, i) for w in (d["title"] + ". " + d["text"]).split())
print("manuals:", {m: len(w) for m, w in words.items()})

def coverage(chunks, budget=250):
    """Average share of the best answer document that fits in the prompt."""
    texts, got = [" ".join(w for w, _ in c) for c in chunks], []
    for q in kb["questions"]:
        used, seen = 0, {g: set() for g in q["gold"]}
        for i in ranking(texts, q["q"]):
            take = chunks[i][:budget - used]; used += len(take)
            for w, src in take:
                if src in seen: seen[src].add(w)
            if used >= budget: break
        full = {g: {w for w in (docs[g]["title"] + ". " + docs[g]["text"]).split()} for g in q["gold"]}
        got.append(max(len(seen[g]) / len(full[g]) for g in q["gold"]))
    return np.mean(got), np.mean(np.array(got) > 0.9)

for size in (25, 50, 100, 200, 400):
    step = int(size * 0.8)
    ch = [w[s:s + size] for w in words.values() for s in range(0, max(1, len(w) - (size - step)), step)]
    c, f = coverage(ch); print(f"fixed {size:3d} words   {len(ch):3d} chunks   answer passage covered {c:4.0%}   nearly complete {f:4.0%}")
sec = [[(w, i) for w in (d["title"] + ". " + d["text"]).split()] for i, d in docs.items()]
c, f = coverage(sec); print(f"split at headings {len(sec):3d} chunks   answer passage covered {c:4.0%}   nearly complete {f:4.0%}")

# --- 2. Metadata: add sister models with near-identical manuals, then filter on the machine named in the question
MACHINE = re.compile(r"NF-200|NF-350|RC-75|VX-40")
sisters = {"NF-200": ("NF-150", "NF-250"), "NF-350": ("NF-300", "NF-400"), "RC-75": ("RC-55", "RC-90"), "VX-40": ("VX-22", "VX-75")}
library = []                                                   # (document, machine or None, text)
for i, d in docs.items():
    text = d["title"] + ". " + d["text"]; found = MACHINE.findall(text)
    m = max(set(found), key=found.count) if found else None
    library.append((i, m, text))
    for s in sisters.get(m, ()): library.append((f"{i} for {s}", s, text.replace(m, s)))
texts = [t for _, _, t in library]
asked = [q for q in kb["questions"] if MACHINE.search(q["q"])]
print(f"\n{len(library)} documents once sister models are added; {len(asked)} questions name a machine")
for method in ("dense", "hybrid"):
    for name in ("no filter", "filter by machine"):
        r, wrong = [], []
        for q in asked:
            want = MACHINE.search(q["q"]).group()
            mask = np.array([m in (want, None) for _, m, _ in library]) if name != "no filter" else None
            order = ranking(texts, q["q"], mask, method == "dense"); ids = [library[i][0] for i in order]
            r.append(min(ids.index(g) + 1 for g in q["gold"] if g in ids))
            wrong.append(np.mean([library[i][1] not in (want, None) for i in order[:4]]))
        r = np.array(r); print(f"{method:6s} {name:18s} hit at 1 {np.mean(r == 1):.0%}   hit at 3 {np.mean(r <= 3):.0%}   chunks in the top 4 about another machine {np.mean(wrong):.0%}")
