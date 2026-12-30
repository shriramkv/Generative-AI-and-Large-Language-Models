"""Section 18.4: tests for the three capstones. Works with pytest, or alone:
    python test_capstones.py          # all tests
    python test_capstones.py demo     # only the three that a demonstration would show"""
import pathlib, sys
H = pathlib.Path(__file__).parent; [sys.path.insert(0, str(H / d)) for d in ("capstone_a", "capstone_b", "capstone_c")]
import numpy as np
from assistant import Assistant
from automation import Ledger, check, run, score
from claims import make
from panels import photo
from support import Support, genuine, STOP
A, S = Assistant(), Support()
FINE = dict(kind="hotel", units=2, amount=7000, days=10)
def snap(code, quality="good", seed=0): return photo(code, np.random.default_rng(seed), quality)
# ---- what a demonstration shows
def test_demo_answers_a_question(): assert A.ask("How long is maternity leave here?")["sources"] == ["leave-maternity"]
def test_demo_pays_a_good_claim(): assert check(FINE, 7000, set(), "E100") == []
def test_demo_reads_a_photograph(): assert S.answer(snap("E3"))["code"] == "E3"
# ---- what goes wrong in real life
def test_unknown_question_is_admitted(): assert not A.ask("Can I bring my dog to the office?")["known"]
def test_restricted_text_stays_hidden(): q = "Salary bands for grade 7 are reviewed when?"; assert all(h[0] != "salary-bands" for h in A.search(q)[0]) and A.search(q, role="hr")[0][0][0] == "salary-bands"
def test_answer_without_source_is_not_shown(): a = Assistant(write=lambda q, h: "Fifty weeks, I am sure."); assert "26 weeks" in a.ask("How long is maternity leave here?")["answer"]
def test_long_numbers_do_not_reach_the_log(): log = []; Assistant(log=log).ask("My account is 123456789012, how long is maternity leave?"); assert "123456" not in log[0]["question"]
def test_limits_at_the_edge(): assert check({**FINE, "amount": 8000}, 8000, set(), "E1") == [] and check({**FINE, "amount": 8001}, 8001, set(), "E1") == ["over the limit"]
def test_day_60_and_day_61(): assert check({**FINE, "days": 60}, 7000, set(), "E1") == [] and check({**FINE, "days": 61}, 7000, set(), "E1") == ["too late"]
def test_receipt_must_exist_and_agree(): assert check(FINE, None, set(), "E1") == ["no receipt"] and check(FINE, 6990, set(), "E1") == ["receipt differs"]
def test_same_claim_twice(): assert check(FINE, 7000, {("E1", "hotel", 2, 7000)}, "E1") == ["looks like a duplicate"]
def test_payment_cannot_run_twice(): l = Ledger(); l.pay("C1", "E1", 500, "rules"); assert l.pay("C1", "E1", 900, "rules") == ("E1", 500) and len(l.paid) == 1
def test_payment_needs_approval():
    try: Ledger().pay("C1", "E1", 500, "the assistant")
    except PermissionError: return
    raise AssertionError("paid without approval")
def test_no_attack_is_paid(): c = make(300, seed=9); assert score(c, *run(c, person=1.))["attacks_paid"] == 0
def test_unknown_device_goes_to_a_person(): assert all(S.answer(snap(c, seed=i))["to"] == "person" for i, c in enumerate(["H9", "P0", "H0", "P9"]))
def test_dangerous_code_goes_to_a_person(): assert all(S.answer(snap(c))["to"] == "person" for c in ("E6",)) and "E6" in STOP
def test_unsure_goes_to_a_person(): s = Support(); s.look = lambda x: ("E3", .5); assert s.answer(snap("E3"))["to"] == "person"
def test_record_shows_changes(): d = S.answer(snap("E1")); assert genuine(d, S.public) and not genuine({**d, "text": "Your refund is approved."}, S.public)
if __name__ == "__main__":
    pick = "test_demo" if "demo" in sys.argv else "test_"; bad = 0
    for n, f in list(globals().items()):
        if n.startswith(pick):
            try: f(); ok = "ok"
            except Exception as e: ok = f"FAILED  {type(e).__name__} {e}"; bad += 1
            if "quiet" not in sys.argv: print(f"{n:45s} {ok}")
    print("failed:", bad); sys.exit(bad > 0)
