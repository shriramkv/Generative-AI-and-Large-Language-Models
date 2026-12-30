"""Section 17.8: finding faulty questions in a machine-written test from the answers of the class. Simulated students.     Needs numpy; seconds."""
import json, numpy as np
Q, WRONG_KEY, UNCLEAR = 20, (4, 13), (8,)
def class_answers(n, r):
    skill = r.normal(0, 1, n); hard = np.linspace(-1.6, 1.4, Q); p = .25 + .75 / (1 + np.exp(-1.6 * (skill[:, None] - hard)))        # four options: a guess is right one time in four
    right = r.random((n, Q)) < p; marked = right.copy()
    for q in WRONG_KEY: marked[:, q] = ~right[:, q] & (r.random(n) < 1 / 3)                                                       # the key names a wrong option, so good students lose the mark
    for q in UNCLEAR: marked[:, q] = r.random(n) < .5                                                                            # two defensible options: a coin decides
    return marked.astype(float)
def analyse(m):
    total = m.sum(1); easy = m.mean(0); disc = np.array([np.corrcoef(m[:, q], total - m[:, q])[0, 1] if 0 < easy[q] < 1 else 0 for q in range(Q)]); return easy, disc
if __name__ == "__main__":
    r = np.random.default_rng(5); e, d = analyse(class_answers(200, r)); out = dict(easy=e.tolist(), disc=d.tolist()); print("question  share right  discrimination")
    for q in range(Q): print(f"{q + 1:5d}     {e[q]:6.0%}      {d[q]:+.2f}", "   <- check" if d[q] < .1 else "")
    out["class size"] = {}
    for n in (30, 60, 120, 200, 500):
        f = np.zeros((1000, Q), bool)
        for i in range(1000): f[i] = analyse(class_answers(n, r))[1] < .1
        bad = [*WRONG_KEY, *UNCLEAR]; good = [q for q in range(Q) if q not in bad]; out["class size"][n] = dict(wrong_key=float(f[:, list(WRONG_KEY)].mean()), unclear=float(f[:, list(UNCLEAR)].mean()), false=float(f[:, good].sum(1).mean())); print(n, "students:", {k: round(v, 2) for k, v in out["class size"][n].items()})
    json.dump(out, open("quiz_items.json", "w"), indent=1)
