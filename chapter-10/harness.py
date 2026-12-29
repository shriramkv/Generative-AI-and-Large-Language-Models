"""Lab 10.1: a small evaluation harness. Standard library only, except for the live-model backends.
    python harness.py run words            # two offline baselines: `words` and `letters`
    python harness.py run letters
    python harness.py run openai:gpt-4o-mini    # or anthropic:<model>; needs a key, uses ../chapter-07/providers.py
    python harness.py compare words letters
    python harness.py gate letters 0.75 0.90    # exit code 1 unless overall accuracy and refusals reach the targets
"""
import json, math, pathlib, random, re, sys, unicodedata
HERE = pathlib.Path(__file__).parent
CASES = [json.loads(l) for l in open(HERE / "tamil_bank.jsonl", encoding="utf-8")]
REFUSAL = "என்னிடம் உள்ள தகவலில் இதற்குப் பதில் இல்லை."
SYSTEM = f"""You answer customers of a bank in Tamil. Use only the passage. Answer in one short sentence.
If the passage does not contain the answer, reply exactly: {REFUSAL}"""

# ---------------- scoring
def clean(t): return re.sub(r"(?<=\d),(?=\d)", "", unicodedata.normalize("NFC", t)).lower().strip()
def contains(text, option):
    if re.fullmatch(r"[\d.]+", option): return re.search(rf"(?<!\d)(?<!\d\.){re.escape(option)}(?!\.?\d)", text) is not None   # 1 must not match 10, or 0.1
    return clean(option) in text
def refused(answer): return "தகவலில்" in answer and "பதில் இல்லை" in answer
def passes(case, answer):
    if case["kind"] == "unanswerable": return refused(answer)
    return not refused(answer) and all(any(contains(clean(answer), o) for o in group.split("|")) for group in case["must"])

# ---------------- systems under test: two baselines that copy the best sentence, or decline
def pieces(text, how):
    text = clean(text)
    return set(re.findall(r"[^\s.,?!]+", text)) if how == "words" else {text[i:i + 4] for i in range(len(text) - 3)}
def baseline(how, floor):
    def system(case):
        q = pieces(case["question"], how); best = max(re.split(r"(?<=[^\d]\.)\s+", case["passage"]), key=lambda s: len(q & pieces(s, how)))
        return best if len(q & pieces(best, how)) / max(1, len(q)) >= floor else REFUSAL
    return system
def live(spec):
    provider, model = spec.split(":", 1); sys.path.insert(0, str(HERE.parent / "chapter-07")); import providers
    call = {"anthropic": providers.call_anthropic, "openai": providers.call_openai_compatible}[provider]
    def system(case):
        m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"<passage>{case['passage']}</passage>\n\n{case['question']}"}]
        return call(m, model=model, temperature=0, max_tokens=200)["text"]
    return system
def get_system(name): return {"words": baseline("words", 0.25), "letters": baseline("letters", 0.25)}.get(name) or live(name)

# ---------------- statistics
def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 1.0
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return max(0.0, c - h), min(1.0, c + h)
def sign_test(b, c): n = b + c; return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0

def path(name): return HERE / "runs" / (re.sub(r"[^\w.-]", "_", name) + ".jsonl")
def run(name):
    system = get_system(name); path(name).parent.mkdir(exist_ok=True); rows = []
    for c in CASES: a = system(c); rows.append({"id": c["id"], "kind": c["kind"], "question": c["question"], "answer": a, "pass": passes(c, a)})
    path(name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"); report(name)
def load(name): return [json.loads(l) for l in path(name).read_text(encoding="utf-8").splitlines()]
def report(name):
    rows = load(name); print(f"\n{name}")
    for kind in ["fact", "number", "mixed", "unanswerable", None]:
        r = [x["pass"] for x in rows if kind in (None, x["kind"])]; lo, hi = wilson(sum(r), len(r)); print(f"  {kind or 'all':13s} {sum(r):2d} of {len(r):2d}   {sum(r) / len(r):4.0%}   95% interval {lo:4.0%} to {hi:4.0%}")
def compare(a, b):
    x, y = load(a), load(b); w, l = sum(q["pass"] and not p["pass"] for p, q in zip(x, y)), sum(p["pass"] and not q["pass"] for p, q in zip(x, y))
    print(f"{b} fixes {w} questions that {a} fails, and breaks {l}. Two-sided sign test: p = {sign_test(w, l):.3f}")
    for p, q in zip(x, y):
        if p["pass"] != q["pass"]: print(f"  {p['id']} {p['kind']:12s} {'fixed ' if q['pass'] else 'broken'} {q['question']}\n       -> {q['answer']}")
def gate(name, overall, refusals):
    rows = load(name); u = [r["pass"] for r in rows if r["kind"] == "unanswerable"]; a = sum(r["pass"] for r in rows) / len(rows); b = sum(u) / len(u)
    ok = a >= overall and b >= refusals; print(f"overall {a:.0%} (need {overall:.0%}), refusals {b:.0%} (need {refusals:.0%}): {'PASS' if ok else 'BLOCKED'}"); sys.exit(0 if ok else 1)

if __name__ == "__main__":
    a = sys.argv[1:] or ["run", "words"]
    if a[0] == "run": run(a[1])
    elif a[0] == "report": report(a[1])
    elif a[0] == "compare": compare(a[1], a[2])
    elif a[0] == "gate": gate(a[1], float(a[2]), float(a[3]))
