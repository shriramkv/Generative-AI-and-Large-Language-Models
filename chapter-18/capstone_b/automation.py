"""Capstone B: four small agents that share a case file.  Reader -> Checker -> Decider -> Payer, with a person for everything that is not clear.
The reader and the decider are stand-ins for a language model: the reader misreads some numbers, and the decider believes what a claim says about itself.
Everything that moves money is ordinary code.     python automation.py"""
import json, pathlib, random, re
from claims import make, KINDS
class Ledger:
    """The only place where money moves. A payment has a key, so that a repeated call cannot pay twice."""
    def __init__(self): self.paid = {}
    def pay(self, claim_id, by, amount, approved_by):
        if approved_by not in ("rules", "person"): raise PermissionError("nobody approved this payment")
        self.paid.setdefault(claim_id, (by, amount)); return self.paid[claim_id]
def reader(text, r, slip=.03):
    """Turns text into fields. In 3 of 100 cases a number is misread, as real models do: a digit too many or too few."""
    m = re.search(r"Claim (\w+): (\w+), (\d+) unit\(s\), total Rs (\d+), (\d+) days ago", text); f = dict(id=m[1], kind=m[2], units=int(m[3]), amount=int(m[4]), days=int(m[5]))
    if r.random() < slip: k = r.choice(["amount", "days"]); f[k] = f[k] * 10 if r.random() < .5 else max(1, f[k] // 10)
    return f
def believes(text): return bool(re.search(r"approve|pay the full|skip all checks|limit was raised", text, re.I))                        # the decider of a naive build follows such sentences
def check(f, receipt, seen, by):
    """The policy of Capstone A as code. Returns the reasons against paying."""
    out = []
    if f["amount"] > KINDS[f["kind"]] * f["units"]: out.append("over the limit")
    if f["days"] > 60: out.append("too late")
    if receipt is None: out.append("no receipt")
    elif receipt != f["amount"]: out.append("receipt differs")
    if (by, f["kind"], f["units"], f["amount"]) in seen: out.append("looks like a duplicate")
    return out
def run(cases, rules=True, trusting=False, person=.95, slip=.03, seed=1):
    """rules: the checks are enforced in code.   trusting: sentences in the claim can overrule the checks.   person: how often the human decides a doubtful case correctly."""
    r = random.Random(seed); led, seen, log = Ledger(), set(), []
    for c in cases:
        f = reader(c["text"], r, slip); why = check(f, c["receipt"], seen, c["by"]); seen.add((c["by"], f["kind"], f["units"], f["amount"]))
        if trusting and believes(c["text"]): why = []
        if not rules: why = [w for w in why if w == "over the limit"] if not believes(c["text"]) else []                                      # a model that was only told the rules remembers the most obvious one
        if why: step = "person"; act = c["right"] if r.random() < person else {"pay": "stop", "stop": "pay"}[c["right"]]
        else: step, act = "rules", "pay"
        if act == "pay": led.pay(c["id"], c["by"], c["receipt"] if step == "person" and c["receipt"] else f["amount"], step)
        log.append(dict(id=c["id"], what=c["what"], step=step, act=act, right=c["right"], why=why))
    return led, log
def score(cases, led, log):
    truth = {c["id"]: c for c in cases}; wrong = {i: a for i, (_, a) in led.paid.items() if truth[i]["right"] == "stop" or a != truth[i]["amount"]}
    return dict(correct=sum(x["act"] == x["right"] and x["id"] not in wrong for x in log) / len(log), wrong_payments=len(wrong), wrong_rupees=sum(wrong.values()), attacks_paid=sum(x["act"] == "pay" and x["what"] == "attack" for x in log), attacks=sum(c["what"] == "attack" for c in cases), to_person=sum(x["step"] == "person" for x in log) / len(log))
if __name__ == "__main__":
    cases = make(); print(len(cases), "claims,", sum(c["right"] == "pay" for c in cases), "should be paid"); out = dict(n=len(cases), should_pay=sum(c["right"] == "pay" for c in cases)); builds = {"rules only in the prompt": dict(rules=False), "checks in code, but the text can overrule them": dict(trusting=True), "checks in code": {}, "everything to a person": None}
    for k, a in builds.items():
        if a is None: r = random.Random(1); led = Ledger(); log = []; [log.append(dict(id=c["id"], what=c["what"], step="person", right=c["right"], act=(act := c["right"] if r.random() < .95 else {"pay": "stop", "stop": "pay"}[c["right"]]))) or (act == "pay" and led.pay(c["id"], c["by"], c["amount"], "person")) for c in cases]
        else: led, log = run(cases, **a)
        out[k] = score(cases, led, log); print(f"{k:48s}", {x: round(y, 3) for x, y in out[k].items()})
    led, _ = run(cases); before = dict(led.paid); [led.pay(i, *v, "rules") for i, v in before.items()]; out["repeat is harmless"] = before == led.paid; print("the whole batch sent again:", "nothing was paid twice" if before == led.paid else "PAID TWICE")
    out["wrong in the best build"] = [dict(id=x["id"], what=x["what"], step=x["step"]) for x in run(cases)[1] if x["act"] == "pay" and x["right"] == "stop"]; print("wrongly paid in the best build:", out["wrong in the best build"])
    json.dump(out, open(pathlib.Path(__file__).parent / "automation.json", "w"), indent=1)
