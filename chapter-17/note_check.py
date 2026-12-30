"""Section 17.4: a checker that compares a drafted medical summary with its source. All patients and notes are invented, and nothing here is medical advice.
The checker finds only what it has a rule for. Standard library; seconds.     python note_check.py"""
import json, random, re
DRUGS = {"metformin": 500, "amlodipine": 5, "atorvastatin": 10, "ramipril": 5, "aspirin": 75, "pantoprazole": 40}
ALLERGY, SIDE, SYMPTOM = ["penicillin", "sulpha drugs", "ibuprofen"], ["left", "right"], ["chest pain", "fever", "breathlessness", "dizziness"]
def patient(r):
    d = r.sample(list(DRUGS), 3); return dict(drugs={x: DRUGS[x] for x in d}, allergy=r.choice(ALLERGY), side=r.choice(SIDE), has=(s := r.sample(SYMPTOM, 2))[0], hasnt=s[1], days=r.choice([7, 14, 30]))
def source(p): return f"Patient reports {p['has']}. Denies {p['hasnt']}. Swelling of the {p['side']} knee. Allergic to {p['allergy']}. Takes " + ", ".join(f"{k} {v} mg" for k, v in p["drugs"].items()) + f". Review in {p['days']} days."
def summary(p, style=0):
    a = f"{p['has'].capitalize()}; no {p['hasnt']}. Swollen {p['side']} knee. Allergy: {p['allergy']}. Medicines: " + ", ".join(f"{k} {v} mg" for k, v in p["drugs"].items()) + f". Review in {p['days']} days."
    return a.replace("Review in 14 days", "Review in two weeks").replace("metformin 500 mg", "metformin 0.5 g") if style else a
def damage(s, p, kind, r):
    d, v = r.choice(list(p["drugs"].items()))
    return {"dose changed": s.replace(f"{d} {v} mg", f"{d} {v * 10} mg"), "medicine exchanged": s.replace(d, r.choice([x for x in DRUGS if x not in p["drugs"]])), "medicine left out": re.sub(rf"(, )?{d} {v} mg", "", s, count=1), "allergy left out": re.sub(r"Allergy: [^.]+\. ", "", s),
            "left and right exchanged": s.replace(p["side"], "left" if p["side"] == "right" else "right"), "'no' lost": s.replace(f"no {p['hasnt']}", p["hasnt"]), "invented diagnosis": s + " Known type 2 diabetes.", "invented reassurance": s + " Patient was told that no tests are needed."}[kind]
def doses(t): return {(m[1], float(m[2])) for m in re.finditer(r"([a-z]+) ([\d.]+) mg", t)}
def check(src, s):
    """Returns the list of complaints. An empty list means only: no rule was broken."""
    out = []; a, b = doses(src), doses(s); out += [f"not in the source: {d} {v:g} mg" for d, v in b - a] + [f"missing: {d} {v:g} mg" for d, v in a - b]
    m = re.search(r"Allergic to ([^.]+)", src); out += [f"allergy missing: {m[1]}"] if m and m[1] not in s else []
    out += [f"wrong side" for x in SIDE if re.search(rf"\b{x}\b", s) and not re.search(rf"\b{x}\b", src)]; m = re.search(r"Denies ([^.]+)", src); out += [f"denied in the source: {m[1]}"] if m and f"no {m[1]}" not in s else []
    out += [f"number not in the source: {x}" for x in re.findall(r"Review in (\d+)", s) if f"in {x} days" not in src]; return out
if __name__ == "__main__":
    r = random.Random(0); n = 500; out = {}; base = [patient(r) for _ in range(n)]
    for k in ("dose changed", "medicine exchanged", "medicine left out", "allergy left out", "left and right exchanged", "'no' lost", "invented diagnosis", "invented reassurance"): out[k] = sum(bool(check(source(p), damage(summary(p), p, k, r))) for p in base) / n
    out["correct, same wording"] = sum(bool(check(source(p), summary(p))) for p in base) / n; out["correct, other wording"] = sum(bool(check(source(p), summary(p, 1))) for p in base) / n
    for k, v in out.items(): print(f"{k:28s} flagged {v:.0%}")
    p = base[0]; print("\nsource: ", source(p), "\nsummary:", summary(p)); json.dump(out, open("note_check.json", "w"), indent=1)
