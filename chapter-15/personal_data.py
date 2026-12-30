"""Section 15.6: finding personal data in text before it is logged. Patterns, a check digit, and what they miss. Standard library only; seconds.
All numbers are invented. The 12-digit identity numbers start with 0 or 1, which real Aadhaar numbers never do.    python personal_data.py"""
import json, random, re
D = [[(i + j) % 5 if i < 5 and j < 5 else (5 + (i + j) % 5 if i < 5 else (5 + (i - j) % 5 if j < 5 else (i - j) % 5)) for j in range(10)] for i in range(10)]          # Verhoeff tables
P = [list(range(10)), [1, 5, 7, 6, 2, 8, 3, 0, 9, 4]]
for _ in range(6): P.append([P[1][x] for x in P[-1]])
def verhoeff(digits):
    """The check used for Aadhaar numbers: catches every single wrong digit and every swap of neighbours."""
    c = 0
    for i, x in enumerate(reversed(digits)): c = D[c][P[i % 8][int(x)]]
    return c == 0
PATTERNS = {"IDENTITY": r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)", "PAN": r"\b[A-Z]{5}\d{4}[A-Z]\b", "PHONE": r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)", "EMAIL": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", "PIN": r"(?<!\d)[1-9]\d{5}(?!\d)"}
def redact(text, check=True):
    def one(kind): return lambda m: m[0] if kind == "IDENTITY" and check and not verhoeff(re.sub(r"\D", "", m[0])) else f"[{kind}]"
    for k, p in PATTERNS.items(): text = re.sub(p, one(k), text)
    return text
r = random.Random(0); num = lambda n, first="0123456789": r.choice(first) + "".join(r.choice("0123456789") for _ in range(n - 1))
def identity():
    b = num(11, "01"); return next(b + str(k) for k in range(10) if verhoeff(b + str(k)))
def order():
    return num(12, "23456789")
if __name__ == "__main__":
    t = "Mitali Ghosh, 45 Lake Road, Kolkata 700029, phone 98300 12345, mitali@example.com, says parcel 1200 4417 8826 is late."; print(t); print(redact(t, check=False)); print(redact(t))
    ids, orders = [identity() for _ in range(5000)], [order() for _ in range(5000)]; f = lambda xs, c: sum("[IDENTITY]" in redact("number " + x, c) for x in xs) / len(xs)
    swap = lambda s, i: s[:i] + s[i + 1] + s[i] + s[i + 2:]; wrong = [swap(x, i) for x in ids for i in [r.randrange(11)] if x[i] != x[i + 1]]
    out = dict(ids=[f(ids, False), f(ids, True)], orders=[f(orders, False), f(orders, True)], swapped=f(wrong, True))
    print(f"identity numbers masked: pattern {out['ids'][0]:.0%}, with check digit {out['ids'][1]:.0%};  12-digit order numbers masked by mistake: {out['orders'][0]:.0%} -> {out['orders'][1]:.1%};  identity numbers with two digits swapped, still masked: {out['swapped']:.0%}")
    print(redact("One two zero zero, four four one seven... my number is nine eight three zero zero one two three four five")); json.dump(out, open("personal_data.json", "w"))
