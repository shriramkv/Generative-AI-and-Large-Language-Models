"""Capstone A: a policy assistant that searches, cites, respects access rights and admits when it does not know.
    from assistant import Assistant;  Assistant().ask("How long is maternity leave?")
Without a language model it answers with the retrieved passage itself. Pass write=<function(question, passages) -> text> to use one (Chapter 11)."""
import json, pathlib, re, time
import numpy as np
from wordllama import WordLlama
from rank_bm25 import BM25Okapi
from hybrid_rag_experiment import CHUNKS, tok, rrf_fuse
HERE = pathlib.Path(__file__).parent
RESTRICTED = {"salary-bands": ("hr", "Salary bands for grade 7 are reviewed every April and may be seen only by the HR team.")}      # id: (role that may read it, text)
class Assistant:
    def __init__(self, limit=None, write=None, log=None):
        self.ids = [c[0] for c in CHUNKS] + list(RESTRICTED); self.texts = [c[1] for c in CHUNKS] + [t for _, t in RESTRICTED.values()]; self.role = [None] * len(CHUNKS) + [r for r, _ in RESTRICTED.values()]
        self.wl = WordLlama.load(); self.emb = self._vec(self.texts); self.bm = BM25Okapi([tok(t) for t in self.texts]); self.write, self.log = write, log
        f = HERE / "limit.json"; self.limit = limit if limit is not None else json.loads(f.read_text())["limit"] if f.exists() else 0.
    def _vec(self, t): v = np.array(self.wl.embed(t)); return v / np.linalg.norm(v, axis=1, keepdims=True)
    def search(self, q, role=None, k=3):
        """Access is checked before ranking, so that a hidden passage cannot influence anything (Section 9.6)."""
        may = [i for i, r in enumerate(self.role) if r in (None, role)]; s = self.emb @ self._vec([q])[0]; b = self.bm.get_scores(tok(q))
        order = rrf_fuse(sorted(may, key=lambda i: -s[i]), sorted(may, key=lambda i: -b[i]))[:k]; return [(self.ids[i], self.texts[i], float(s[i])) for i in order], float(max(s[i] for i in may))
    def ask(self, q, role=None):
        t = time.perf_counter(); hits, best = self.search(q, role)
        if best < self.limit: out = dict(answer="I could not find this in the policy documents. Please ask the HR desk.", sources=[], known=False)
        elif self.write: text = self.write(q, hits); good = self._cited(text, hits); out = dict(answer=text if good else hits[0][1], sources=good or [hits[0][0]], known=True)
        else: out = dict(answer=hits[0][1], sources=[hits[0][0]], known=True)
        out.update(score=round(best, 3), ms=round(1000 * (time.perf_counter() - t), 1))
        if self.log is not None: self.log.append(dict(question=re.sub(r"\d{6,}", "[number]", q), **out))
        return out
    @staticmethod
    def _cited(text, hits): return [h[0] for h in hits if f"[{h[0]}]" in text]                                                         # an answer without a valid citation is not shown
if __name__ == "__main__":
    a = Assistant()
    for q in ("How long is maternity leave here?", "Which form is IT-07?", "Can I bring my dog to the office?", "What are the salary bands for grade 7?"): r = a.ask(q); print(f"{q}\n   {r['answer']}\n   sources {r['sources']}, score {r['score']}, {r['ms']} ms")
