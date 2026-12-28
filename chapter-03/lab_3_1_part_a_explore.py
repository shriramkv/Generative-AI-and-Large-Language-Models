# Lab 3.1 Part A: explore pretrained word vectors (WordLlama, included in its pip package, no download)
import numpy as np
from wordllama import WordLlama

GROUPS = {
    "people":  "king queen man woman prince princess boy girl father mother uncle aunt actor actress",
    "places":  "india france italy japan germany spain delhi paris rome tokyo berlin madrid chennai",
    "machine": "pump valve motor turbine bearing gearbox compressor engine pipe boiler",
    "food":    "mango banana rice bread apple tea coffee sugar milk curry",
    "action":  "walk walking swim swimming run running eat eating sing singing",
    "other":   "good bad great terrible bank river money loan water happy sad doctor nurse engineer teacher",
}
words = " ".join(GROUPS.values()).split()
E = WordLlama.load().embed(words, norm=True)                # one unit-length row per word
row = {w: E[i] for i, w in enumerate(words)}
print(E.shape)

def nearest(v, skip=(), k=4):
    s = E @ (v / np.linalg.norm(v))
    order = [i for i in np.argsort(-s) if words[i] not in skip]
    return [(words[i], round(float(s[i]), 2)) for i in order[:k]]

for w in ("pump", "mango", "king", "good", "bank"):
    print(f"{w:7s}", nearest(row[w], skip=(w,)))
print()
for a, b, c, want in (("king", "man", "woman", "queen"), ("paris", "france", "italy", "rome"), ("tokyo", "japan", "germany", "berlin"),
                      ("walking", "walk", "swim", "swimming"), ("actor", "man", "woman", "actress"), ("uncle", "man", "woman", "aunt")):
    v = row[a] - row[b] + row[c]
    print(f"{a} - {b} + {c}: expected {want:9s} got {nearest(v, (a, b, c), 2)}   if inputs allowed: {nearest(v, (), 1)[0][0]}")
