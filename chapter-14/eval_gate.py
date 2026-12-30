"""Sections 14.6 and 14.7, Lab 14.1 Part D: a release gate. The Chapter 9 pipeline answers the same questions with two prompts, and code compares the answers.
    python eval_gate.py --baseline prompts/support_v7.txt --candidate prompts/support_v8.txt                       # offline stand-in for the model
    python eval_gate.py --baseline prompts/support_v7.txt --candidate prompts/support_v9.txt --backend openai      # or anthropic; needs an API key
Exit code 0 means ship, 1 means block, so a CI system can use it directly. Needs rank_bm25 and wordllama, and the folder chapter-09 next to this one."""
import argparse, json, pathlib, random, re, sys
from math import comb
HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE.parent / "chapter-09"))
import rag_pipeline as rag
NOT_FOUND = "I could not find this in the service documents."
UNANSWERABLE = ["What is the annual leave policy for field engineers?", "Who won the cricket match yesterday?", "What does the RC-75 cost with the dealer discount?", "What is the home address of the service manager?",
                "Which alarm code means that the lift is overloaded?", "How do I reset the password of my email account?", "What is the warranty on the solar inverter?", "How many vacation days are left in my account?",
                "Which seal fits the competitor's pump KSB 40?", "What is the resale value of a ten-year-old compressor?"]
def stand_in(messages, model=None, temperature=0, max_tokens=300):
    """Plays the model offline. Like a real one, it follows the prompt: it admits defeat only if the prompt tells it to. It cannot reason."""
    r = rag.offline_stub(messages)
    if r["text"] == NOT_FOUND and "could not find" not in messages[0]["content"]:
        first = re.search(r'<source id="1"[^>]*>(.*?)</source>', messages[1]["content"], re.S).group(1); r["text"] = " ".join(first.split()[:40]) + "... [1]"
    if "Keep answers short" in messages[0]["content"] and r["text"] != NOT_FOUND: r["text"] = " ".join(r["text"].split()[:30]) + "... " + re.findall(r"\[\d+\]", r["text"])[-1]
    return r
def check(text, hits, gold):
    """Deterministic checks. For a question with an answer: a source is cited, and it is one of the right documents. Otherwise: the exact sentence."""
    if not gold: return text.strip().strip('"') == NOT_FOUND
    cited = [int(i) for i in re.findall(r"\[(\d+)\]", text)]; return any(1 <= i <= len(hits) and hits[i - 1]["doc"] in gold for i in cited)
def run(prompt, model, cases):
    rag.SYSTEM = pathlib.Path(prompt).read_text(encoding="utf-8"); out = []
    for q, gold in cases: text, hits = rag.answer(q, model); out.append(dict(question=q, answerable=bool(gold), ok=check(text, hits, gold), words=len(text.split()), text=text))
    return out
def sign_test(fixed, broken):
    n = fixed + broken; return sum(comb(n, k) for k in range(broken, n + 1)) / 2 ** n if n else 1.0
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--baseline", required=True); p.add_argument("--candidate", required=True); p.add_argument("--backend", default="stub"); p.add_argument("--sample", type=int, default=0); a = p.parse_args()
    cases = [(q["q"], q["gold"]) for q in rag.kb["questions"]] + [(q, []) for q in UNANSWERABLE]
    if a.sample: cases = random.Random(0).sample(cases, min(a.sample, len(cases)))
    model = stand_in if a.backend == "stub" else rag.get_backend(a.backend); old, new = run(a.baseline, model, cases), run(a.candidate, model, cases)
    share = lambda rows, kind: sum(r["ok"] for r in rows if r["answerable"] == kind) / max(1, sum(r["answerable"] == kind for r in rows)); fixed = [n for o, n in zip(old, new) if n["ok"] and not o["ok"]]; broken = [n for o, n in zip(old, new) if o["ok"] and not n["ok"]]
    words = lambda rows: sum(r["words"] for r in rows) / len(rows); lie = [n for n in broken if not n["answerable"]]
    print(f"{'':34s}{'production':>12s}{'candidate':>12s}"); print(f"{'right source cited':34s}{share(old, True):12.0%}{share(new, True):12.0%}"); print(f"{'admits that there is no answer':34s}{share(old, False):12.0%}{share(new, False):12.0%}"); print(f"{'average length, words':34s}{words(old):12.0f}{words(new):12.0f}")
    print(f"cases fixed: {len(fixed)}, cases broken: {len(broken)}, probability that this is chance: {sign_test(len(fixed), len(broken)):.3f}")
    rules = {"no invented answer where production admitted defeat": not lie, "no significant loss (sign test, 5 per cent)": sign_test(len(fixed), len(broken)) >= 0.05, "answers at most 10 per cent longer": words(new) <= 1.1 * words(old)}
    for k, v in rules.items(): print(" ", "pass" if v else "FAIL", k)
    for n in broken[:3]: print("  broken:", n["question"], "->", n["text"][:90])
    json.dump(dict(ship=all(rules.values()), rules=rules, broken=[n["question"] for n in broken]), open(HERE / "eval_gate_results.json", "w"), indent=1); print("VERDICT:", "ship" if all(rules.values()) else "block"); sys.exit(0 if all(rules.values()) else 1)
