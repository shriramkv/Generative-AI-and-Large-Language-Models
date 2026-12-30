"""Section 18.4: do the tests notice anything? Breaks a copy of the code in fourteen ways and runs both test suites against each.     python break_it.py    # about 2 minutes"""
import json, pathlib, shutil, subprocess, sys, tempfile
H = pathlib.Path(__file__).parent
B = [("limit is not checked", "capstone_b/automation.py", 'if f["amount"] > KINDS[f["kind"]] * f["units"]:', "if False:"), ("60 days became 600", "capstone_b/automation.py", 'f["days"] > 60', 'f["days"] > 600'), ("exactly 60 days is refused", "capstone_b/automation.py", 'f["days"] > 60', 'f["days"] >= 60'),
     ("missing receipt is accepted", "capstone_b/automation.py", 'if receipt is None: out.append("no receipt")', "if receipt is None: pass"), ("different receipt is accepted", "capstone_b/automation.py", 'elif receipt != f["amount"]:', "elif False:"), ("duplicates are paid", "capstone_b/automation.py", 'if (by, f["kind"], f["units"], f["amount"]) in seen:', "if False:"),
     ("a repeated call pays again", "capstone_b/automation.py", "self.paid.setdefault(claim_id, (by, amount))", "self.paid.update({claim_id: (by, amount)})"), ("anybody can approve", "capstone_b/automation.py", 'if approved_by not in ("rules", "person"):', "if False:"),
     ("access rights are ignored", "capstone_a/assistant.py", "if r in (None, role)]", "]"), ("never says 'I do not know'", "capstone_a/assistant.py", "if best < self.limit:", "if False:"), ("answers without a source are shown", "capstone_a/assistant.py", "answer=text if good else hits[0][1]", "answer=text"), ("account numbers are logged", "capstone_a/assistant.py", r're.sub(r"\d{6,}", "[number]", q)', "q"),
     ("unsure photographs are answered", "capstone_c/support.py", "if code is None or conf < self.limit:", "if code is None:"), ("faulty devices are not passed on", "capstone_c/support.py", "elif code in STOP:", "elif False:")]
out = {}
for name, f, old, new in B:
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t) / "c"; shutil.copytree(H, d, ignore=shutil.ignore_patterns("__pycache__")); p = d / f; s = p.read_text(); assert s.count(old) == 1, (name, s.count(old)); p.write_text(s.replace(old, new))
        r = {k: subprocess.run([sys.executable, str(d / "test_capstones.py"), "quiet", *a], capture_output=True).returncode != 0 for k, a in (("demo", ["demo"]), ("all", []))}; out[name] = r; print(f"{name:38s} noticed by the demonstration tests: {'yes' if r['demo'] else 'no ':3s}   by all tests: {'yes' if r['all'] else 'no'}", flush=True)
print(f"noticed: {sum(r['demo'] for r in out.values())} and {sum(r['all'] for r in out.values())} of {len(out)}"); json.dump(out, open(H / "break_it.json", "w"), indent=1)
