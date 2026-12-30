"""Capstone C: photograph -> code -> help article -> answer, with a signed record of what the machine did.     python support.py"""
import hashlib, json, pathlib, sys, numpy as np, torch, torch.nn.functional as F
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from panels import CODES, photo
from see import load
HELP = {"E1": "No signal on the line. Check that the cable sits firmly in the socket marked WAN.", "E2": "Wrong user name or password for the connection. Enter the data from your contract letter.", "E3": "The router is too hot. Switch it off for ten minutes and place it upright, away from the television.", "E4": "The software is out of date. Keep the router switched on; it updates itself between 2 and 4 at night.",
        "E5": "Too many devices. Switch off wireless on devices that you do not use.", "E6": "The memory is faulty. Please contact the service; the router will be exchanged.", "E7": "The address is already in use. Restart the router and the second router, if you have one.", "E8": "The power supply is weak. Use only the original adapter."}
STOP = {"E6"}                                                                                             # cases that always go to a person
class Support:
    def __init__(self): self.m, self.T, self.limit = load(); self.key = Ed25519PrivateKey.generate(); self.public = self.key.public_key()
    @torch.no_grad()
    def look(self, x): p = F.softmax(self.m(torch.tensor(x.transpose(2, 0, 1)[None])) / self.T, 1)[0].numpy(); k = int(p.argmax()); return (CODES[k] if k < len(CODES) else None), float(p[k])
    def answer(self, x):
        code, conf = self.look(x)
        if code is None or conf < self.limit: d = dict(to="person", text="I cannot read the display with certainty. Please send another photograph without reflections, or a colleague will call you.", code=None)
        elif code in STOP: d = dict(to="person", text=f"Your display shows {code}. A colleague will arrange the exchange.", code=code)
        else: d = dict(to="customer", text=f"I read {code} on the display. Is that right? If so: {HELP[code]}", code=code)        # the question lets the customer catch a misreading
        d.update(confidence=round(conf, 3), picture=hashlib.sha256(x.tobytes()).hexdigest()[:16], made_by="machine"); d["signature"] = self.key.sign(json.dumps(d, sort_keys=True).encode()).hex(); return d
def genuine(d, public):
    try: public.verify(bytes.fromhex(d["signature"]), json.dumps({k: v for k, v in d.items() if k != "signature"}, sort_keys=True).encode()); return True
    except Exception: return False
def measure(s, n=2000, seed=77):
    """The whole chain on what customers send: seven in ten photographs are good, and one device in twenty is unknown."""
    r = np.random.default_rng(seed); c = dict(right=0, wrong=0, person=0, unknown_wrong=0, unknown=0)
    for _ in range(n):
        u = r.random() < .05; code = ["H9", "P0", "H0", "P9"][r.integers(4)] if u else CODES[r.integers(8)]; d = s.answer(photo(code, r, "good" if r.random() < .7 else ["blurred", "dark", "glare"][r.integers(3)])); c["unknown"] += u
        if d["code"] is None: c["person"] += 1
        elif d["code"] == code: c["right"] += 1
        else: c["wrong"] += 1; c["unknown_wrong"] += u
    return {k: v / n for k, v in c.items()}
if __name__ == "__main__":
    s = Support(); r = np.random.default_rng(5)
    for code, q in (("E3", "good"), ("E6", "glare"), ("E2", "dark"), ("H9", "good")): d = s.answer(photo(code, r, q)); print(f"{code} {q:5s} -> {d['to']:8s} {d['confidence']:.2f}  {d['text']}")
    print("record genuine:", genuine(d, s.public), "  after a change:", genuine({**d, "text": "Your refund is approved."}, s.public)); out = measure(s); print("whole chain:", {k: f"{v:.1%}" for k, v in out.items()}); json.dump(out, open(pathlib.Path(__file__).parent / "support.json", "w"), indent=1)
