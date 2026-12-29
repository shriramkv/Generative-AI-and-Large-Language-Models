"""Section 6.3: a pretraining data pipeline in miniature. Needs gutenberg.txt from chapter-03 (run its download_data.py).
We hide known rubbish among 2,000 real passages, clean the collection, and count what was caught."""
import hashlib, random, re, time

random.seed(42)
words = open("gutenberg.txt", encoding="utf-8").read().split()
good = [" ".join(words[i:i + 80]) for i in random.sample(range(0, len(words) - 80, 80), 2000)]
SOME = [w for w in set(words[:200_000]) if w.isalpha()]

def light_edit(doc, share):                       # change a share of the words, as a rewritten web page would
    w = doc.split()
    for i in random.sample(range(len(w)), int(share * len(w))):
        w[i] = random.choice(SOME)
    return " ".join(w)

exam = random.sample(good, 20)                    # pretend these passages are in a benchmark's test set
docs = [(d, "good") for d in good if d not in exam] + [(d, "test question") for d in exam]
docs += [(d, "exact copy") for d in random.choices(good, k=400)]
docs += [(light_edit(d, 0.03), "near copy, 3% changed") for d in random.sample(good, 200)]
docs += [(light_edit(d, 0.20), "rewrite, 20% changed") for d in random.sample(good, 200)]
docs += [("Home | About | Login | Cart (0) | Contact | Privacy | " * random.randint(3, 9), "menu text") for _ in range(200)]
docs += [("best cheap price buy now " * random.randint(10, 30), "keyword spam") for _ in range(200)]
docs += [(" ".join(random.choices(SOME, k=8)), "too short") for _ in range(200)]
random.shuffle(docs)

def count(items):
    c = {}
    for _, kind in items:
        c[kind] = c.get(kind, 0) + 1
    return c

def normalise(d): return re.findall(r"\w+", d.lower())
def shingles(d, n=5):
    w = normalise(d)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}

# stage 1: simple quality rules
def passes_rules(d):
    w = normalise(d)
    if len(w) < 20: return False                              # too short to teach anything
    if len(set(w)) / len(w) < 0.4: return False               # the same few words again and again
    if d.count("|") / len(w) > 0.1: return False              # navigation menus
    return True

# stage 2: exact duplicates, by hash
def drop_exact(items):
    seen, out = set(), []
    for d, kind in items:
        h = hashlib.md5(" ".join(normalise(d)).encode()).digest()
        if h not in seen:
            seen.add(h); out.append((d, kind))
    return out

# stage 3: near duplicates, by MinHash with banding
P = (1 << 61) - 1
HASHES = [(random.randrange(1, P), random.randrange(P)) for _ in range(64)]
def minhash(s):
    base = [int.from_bytes(hashlib.md5(x.encode()).digest()[:7], "big") for x in s]
    return [min((a * h + b) % P for h in base) for a, b in HASHES]

def drop_near(items, threshold=0.5, rows=4):
    buckets, out, compared = {}, [], 0
    for d, kind in items:
        s = shingles(d); sig = minhash(s)
        keys = [(i, tuple(sig[i:i + rows])) for i in range(0, 64, rows)]
        rivals = {j for k in keys for j in buckets.get(k, ())}
        compared += len(rivals)
        if any(len(s & out[j][2]) / len(s | out[j][2]) >= threshold for j in rivals):
            continue
        for k in keys: buckets.setdefault(k, []).append(len(out))
        out.append((d, kind, s))
    print(f"   comparisons made: {compared:,} instead of {len(items) * (len(items) - 1) // 2:,}")
    return [(d, kind) for d, kind, _ in out]

# stage 4: contamination: remove anything that shares a long run of words with the test set
exam_grams = set().union(*(shingles(d, 13) for d in exam))
def drop_contaminated(items): return [(d, k) for d, k in items if not (shingles(d, 13) & exam_grams)]

print("start             ", len(docs), count(docs))
for name, stage in (("quality rules", lambda x: [i for i in x if passes_rules(i[0])]), ("exact duplicates", drop_exact),
                    ("near duplicates", drop_near), ("test-set overlap", drop_contaminated)):
    t0 = time.time(); docs = stage(docs)
    print(f"{name:18s}", len(docs), count(docs), f"{time.time() - t0:.1f} s")

a = "the pump in unit three was stopped after a loud noise from the bearing"
b = "the pump in unit three was stopped after a strange noise from the bearing"
sa, sb = shingles(a, 3), shingles(b, 3)
print("\nworked example:", len(sa), len(sb), "shared", len(sa & sb), "union", len(sa | sb), f"Jaccard {len(sa & sb) / len(sa | sb):.3f}")
ma, mb = minhash(sa), minhash(sb)
print("MinHash estimate from 64 hashes:", sum(x == y for x, y in zip(ma, mb)) / 64)
for s in (0.2, 0.5, 0.8): print(f"similarity {s}: chance of being compared {1 - (1 - s ** 4) ** 16:.3f}")
