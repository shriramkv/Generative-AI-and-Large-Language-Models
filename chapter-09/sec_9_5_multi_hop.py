"""Section 9.5: two-hop questions with one round of search, two rounds, and a small knowledge graph."""
import re
from collections import defaultdict
from rag_pipeline import kb, hybrid_search

two_hop = [   # question, first document (names the machine), documents that then hold the answer
 ("How often are the bearings greased on the pump that uses seal kit NF-MS-2210?", {"SPEC-301", "SOP-102"}, {"SOP-103"}),
 ("How many litres of oil are in the machine that raises alarm E-117?", {"TRB-502"}, {"SPEC-601", "SOP-402"}),
 ("How loud is the machine that is fitted with separator element RC-SEP-220?", {"SOP-402", "TRB-505"}, {"SPEC-601"}),
 ("What is the motor power of the pump whose front clearance is set by backing off one sixth of a turn?", {"SOP-104"}, {"SPEC-302"}),
 ("Where is the acceleration time set on the unit that shows fault F-07?", {"VFD-702"}, {"VFD-701"}),
 ("What is the maximum working pressure of the unit that contains thermostatic valve RC-TV-031?", {"TRB-501"}, {"SPEC-601"}),
 ("Which parameter shows energy savings on the unit that accepts braking resistor VX-BR-400?", {"VFD-702"}, {"VFD-704"}),
 ("How often are the bearings greased on the pump with casing liner NF-350-LN-03?", {"SPEC-302"}, {"SOP-103"})]
MACHINE = re.compile(r"\b(?:NF-200|NF-350|RC-75|VX-40)\b(?!-)")
CODE = re.compile(r"\b(?:NF|RC|VX)-[A-Z0-9]+(?:-[A-Z0-9]+)*\b|\bE-\d{3}\b|\bF-\d{2}\b")

def one_round(q, n=6): return hybrid_search(q)[:n]
def two_rounds(q, n=6):
    first = hybrid_search(q)[:n // 2]
    m = next((m for c in first for m in MACHINE.findall(c["text"])), None)   # first machine named; a model does this in production
    if m is None: return one_round(q, n)
    rest = re.sub(r"\b(?:on|in|of|that)?\s*the (?:pump|machine|unit)\b.*", "", q)
    second = [c for c in hybrid_search(f"{rest} {m}") if c not in first]
    return first + second[:n - len(first)]

for n in (2, 4, 6):
    for name, f in (("one round ", one_round), ("two rounds", two_rounds)):
        got = [{c["doc"] for c in f(q, n)} for q, _, _ in two_hop]
        good = [bool(g & a) and bool(g & b) for g, (_, a, b) in zip(got, two_hop)]
        print(f"{n} chunks, {name}: both hops found for {sum(good)} of {len(two_hop)}   missed: {[i + 1 for i, x in enumerate(good) if not x]}")

# --- a tiny knowledge graph: documents and the codes they mention
graph = defaultdict(set)
for d in kb["docs"]:
    for code in set(CODE.findall(d["title"] + " " + d["text"])): graph[code].add(d["id"]); graph[d["id"]].add(code)
codes = [n for n in graph if n not in {d["id"] for d in kb["docs"]}]
print(f"\ngraph: {len(codes)} codes, {len(kb['docs'])} documents, {sum(len(graph[c]) for c in codes)} links")
left, comps = set(graph), []
while left:
    todo, comp = [left.pop()], set()
    while todo:
        n = todo.pop(); comp.add(n)
        for m in graph[n] & left: left.discard(m); todo.append(m)
    comps.append(sorted(comp))
print("communities:", [(len(c), [x for x in c if MACHINE.fullmatch(x)]) for c in sorted(comps, key=len, reverse=True)])
faults = {d["id"] for d in kb["docs"] if d["id"].startswith(("TRB", "VFD-702", "VFD-703"))}
service = {d["id"] for d in kb["docs"] if d["id"].startswith("SOP")}
print("parts that appear in both a service procedure and a fault guide:",
      {c: sorted(graph[c] & (faults | service)) for c in sorted(codes) if graph[c] & faults and graph[c] & service and not MACHINE.fullmatch(c)})
for q, a, b in two_hop[:2]:
    start = CODE.findall(q); docs1 = set().union(*(graph[s] for s in start)); ms = {m for x in docs1 for m in graph[x] if MACHINE.fullmatch(m)}
    print(start, "->", sorted(docs1), "->", ms, "->", sorted(set().union(*(graph[m] for m in ms))))
