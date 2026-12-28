# Lab 3.1 Part C: squeeze the vectors into two dimensions and plot them (run Parts A and B first)
import json
import numpy as np
from sklearn.decomposition import PCA
from wordllama import WordLlama

pick = {"family": "father mother brother sister son daughter".split(),
        "sea": "sea ship shore waves wind sail".split(),
        "food": "bread wine meat milk honey fruit".split(),
        "numbers": "three five seven eight ten twenty".split()}
words = [w for g in pick.values() for w in g]
own = np.load("vectors.npz")
index = {w: i for i, w in enumerate(own["vocab"])}
ours = own["sgns"][[index[w] for w in words]]
ours = ours / np.linalg.norm(ours, axis=1, keepdims=True)
pre = WordLlama.load().embed(words, norm=True)
label = np.repeat(np.arange(4), 6)
plots = {}
for name, M in (("our skip-gram", ours), ("pretrained", pre)):
    pca = PCA(2).fit(M)
    S = M @ M.T; np.fill_diagonal(S, -9)
    top5 = np.argsort(-S, 1)[:, :5]
    print(f"{name}: two dimensions keep {pca.explained_variance_ratio_.sum():.0%} of the variance; "
          f"{(label[top5] == label[:, None]).mean():.0%} of the five nearest words share the group (chance {5 / 23:.0%})")
    plots[name] = pca.transform(M).round(4).tolist()
json.dump({"words": words, "groups": list(pick), "xy": plots}, open("projection.json", "w"))
try:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (name, xy) in zip(axes, plots.items()):
        for g in range(4):
            pts = np.array(xy)[label == g]
            ax.scatter(*pts.T, label=list(pick)[g])
        for w, p in zip(words, xy):
            ax.annotate(w, p)
        ax.set_title(name); ax.legend()
    fig.savefig("word_map.png", dpi=150); print("saved word_map.png")
except ImportError:
    print("install matplotlib to draw the map")
