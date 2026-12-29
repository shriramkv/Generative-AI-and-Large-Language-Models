"""Section 9.7: retrieval metrics by hand, and a cheap check that every value in an answer came from the sources."""
import math, re

def hit(rel, k): return any(rel[:k])
def rr(rel): return next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0)
def dcg(rel, k): return sum(r / math.log2(i + 2) for i, r in enumerate(rel[:k]))
def ndcg(rel, k): return dcg(rel, k) / dcg(sorted(rel, reverse=True), k)
def context_precision(rel):
    return sum(sum(rel[:i + 1]) / (i + 1) for i, r in enumerate(rel) if r) / max(1, sum(rel))

A, B = [0, 2, 0, 1, 0], [2, 1, 0, 0, 0]          # graded relevance of the five results
for n, r in (("system A", A), ("system B", B)):
    print(n, r, f"RR {rr(r):.2f}  DCG {dcg(r, 5):.3f}  nDCG {ndcg(r, 5):.3f}  context precision {context_precision([int(x > 0) for x in r]):.2f}")

CODES = re.compile(r"\b[A-Z]{1,4}-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")
NUM = re.compile(r"(?<![\w-])\d[\d,]*(?:\.\d+)?(?![\w-])")
def unsupported(answer, sources):
    """Codes and numbers in the answer that appear in none of the sources."""
    text = " ".join(sources); body = re.sub(r"\[\d+\]", "", answer)
    norm = lambda s: s.replace(",", "")
    have = set(CODES.findall(text)) | {norm(x) for x in NUM.findall(text)}
    return [v for v in CODES.findall(body) + [norm(x) for x in NUM.findall(body)] if v not in have]

if __name__ == "__main__":
    src = ["Replace the intake air filter RC-AF-090 every 2,000 hours, or sooner if the differential pressure indicator turns red.",
           "Replace the oil filter RC-OF-118 and the separator element RC-SEP-220 at the same time."]
    for a in ("Fit intake air filter RC-AF-090 every 2,000 hours [1].",
              "Fit oil filter RC-OF-181 [2].",
              "Fit filter RC-AF-090 every 4,000 hours [1].",
              "Replace the oil filter RC-OF-118 every 2,000 hours [1][2].",
              "Clean the element with compressed air before refitting it [1]."):
        print(f"{str(unsupported(a, src)):16s} {a}")
