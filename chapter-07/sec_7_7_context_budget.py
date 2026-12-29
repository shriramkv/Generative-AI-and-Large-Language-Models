"""Section 7.7: what should the model see at turn 40? Three ways of keeping a long conversation.
Token counts are estimates (four characters per token); the test asks which facts are still visible, not how a model behaves."""
import random, re

random.seed(7)
tok = lambda s: max(1, len(s) // 4)
SYSTEM = "You are a claims assistant for a general insurance company in India. " * 20
CHAT = ["Can you tell me how long this usually takes?", "I am at work now, please keep it short.", "My cousin had a similar case last year.",
        "Is there a mobile app for this?", "Thank you, that is helpful.", "Sorry, I was away for some time."]
FACTS = {2: "My policy number is HLT-77310.", 5: "Please reply only in Tamil, my father reads these.", 9: "The hospital is Apollo, Greams Road.",
         17: "Correction: the admission date was 14/01/2026, not 12/01/2026.", 36: "The total bill is 86,400 rupees."}
KEYS = {"policy number": "HLT-77310", "language": "Tamil", "hospital": "Apollo", "corrected date": "14/01/2026", "bill": "86,400"}
turns = []
for t in range(1, 41):
    user = FACTS.get(t, random.choice(CHAT))
    turns.append((user, "Thank you for the message. " + "Here is some general information about the process. " * random.randint(8, 16)))

def full(t): return [m for turn in turns[:t - 1] for m in turn]
def window(t, k=6): return [m for turn in turns[max(0, t - 1 - k):t - 1] for m in turn]
def notes(t):                                   # facts written down as they arrive; a real system asks a model to do this
    kept = [u for u, _ in turns[:t - 1] if re.search(r"\d|only in|hospital is", u)]
    return ["NOTES SO FAR:\n- " + "\n- ".join(kept)] if kept else []

for name, build in (("full history", full), ("last 6 turns", window), ("notes + last 6 turns", lambda t: notes(t) + window(t))):
    total = sum(tok(SYSTEM) + sum(map(tok, build(t))) + tok(turns[t - 1][0]) for t in range(1, 41))
    last = "\n".join(build(40))
    seen = [k for k, v in KEYS.items() if v in last]
    print(f"{name:22s} input at turn 40: {tok(SYSTEM) + tok(last):6,d}   whole conversation: {total:8,d}   facts visible: {len(seen)}/5 {seen}")

def pack(parts, budget):
    """Fill a token budget in order of importance. parts: (importance, name, text); lower number = more important."""
    chosen, used = [], 0
    for _, name, text in sorted(parts):
        if used + tok(text) <= budget:
            chosen.append(name); used += tok(text)
    return chosen, used
parts = [(1, "system rules", "x" * 3200), (1, "current message", "x" * 400), (2, "notes", "x" * 800), (3, "policy record", "x" * 2400),
         (4, "top passages", "x" * 6000), (5, "recent turns", "x" * 4800), (6, "older turns", "x" * 24000)]
print("\npacked into 4,500 tokens:", *pack(parts, 4500))

s, m, u, n = 800, 200, 50, 40                                          # Solved Example 7.9
print("worked example, full:", n * (s + u) + m * n * (n - 1) // 2, " window of 8:", n * (s + u) + m * sum(min(t, 8) for t in range(n)))
fixed_, var, req = 2000, 200, 1000                                     # Solved Example 7.10
plain, cached = req * (fixed_ + var), 1.25 * fixed_ + (req - 1) * 0.1 * fixed_ + req * var
print(f"caching: {plain:,} against {cached:,.0f} token-equivalents, saving {1 - cached / plain:.0%}")
