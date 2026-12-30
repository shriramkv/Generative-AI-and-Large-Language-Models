"""Section 13.6: a generator proposes game levels, and code checks them. Standard library only; a few seconds.
A small model learns from example levels which tile tends to follow its neighbours. It knows nothing about whether a level can be finished."""
import collections, random
W, H = 24, 11
def example(r):
    """A hand-made rule for good levels: caves dug by a wandering digger from the start S to the exit E, with some extra rooms and gold."""
    g = [["#"] * W for _ in range(H)]; x, y = 1, r.randrange(2, H - 2); g[y][x] = "S"
    while x < W - 2:
        dx, dy = r.choice([(1, 0), (1, 0), (0, 1), (0, -1), (1, 0)]); x, y = min(W - 2, x + dx), min(H - 2, max(1, y + dy)); g[y][x] = "." if g[y][x] == "#" else g[y][x]
    g[y][x] = "E"
    for _ in range(r.randrange(2, 5)):
        a, b = r.randrange(2, W - 5), r.randrange(1, H - 4)
        for i in range(b, b + 3):
            for j in range(a, a + 4): g[i][j] = "." if g[i][j] == "#" else g[i][j]
    for _ in range(4): i, j = r.randrange(1, H - 1), r.randrange(2, W - 2); g[i][j] = "o" if g[i][j] == "." else g[i][j]
    return ["".join(q) for q in g]
def reach(g, start):
    seen, todo = {start}, [start]
    while todo:
        y, x = todo.pop()
        for a, b in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= a < H and 0 <= b < W and (a, b) not in seen and g[a][b] != "#": seen.add((a, b)); todo.append((a, b))
    return seen
find = lambda g, c: [(y, x) for y in range(H) for x in range(W) if g[y][x] == c]
def playable(g): s, e = find(g, "S"), find(g, "E"); return len(s) == 1 and len(e) == 1 and e[0] in reach(g, s[0])
ctx = lambda g, y, x: (g[y - 1][x - 1:x + 2] if y else "###", g[y][x - 1] if x else "#", g[y][x - 2] if x > 1 else "#", "ends" if x in (1, W - 2) else "middle", y in (0, H - 1) or x in (0, W - 1))
def learn(levels):
    c = collections.defaultdict(collections.Counter)
    for g in levels:
        for y in range(H):
            for x in range(W):
                k = ctx(g, y, x)
                for n in range(len(k)): c[k[n:]][g[y][x]] += 1
    return c
def invent(c, r):
    g = []
    for y in range(H):
        g.append("")
        for x in range(W):
            k = ctx(g, y, x); q = next(c[k[n:]] for n in range(len(k)) if sum(c[k[n:]].values()) >= 3); g[y] += r.choices(list(q), q.values())[0]
    return g
def repair(g, r):
    """Fixes in code: exactly one start and one exit, then a corridor through the walls wherever the two are not connected."""
    g = [list(q) for q in g]
    for c, x in (("S", 1), ("E", W - 2)):
        f = find(g, c); keep = r.choice(f) if f else (r.choice([y for y in range(1, H - 1) if g[y][x] != "S"]), x)
        for y, z in f: g[y][z] = "."
        g[keep[0]][keep[1]] = c
    dug = 0
    while not playable(g):
        e = find(g, "E")[0]; y, x = min(reach(g, find(g, "S")[0]), key=lambda p: abs(p[0] - e[0]) + abs(p[1] - e[1])); y2, x2 = (y, x + (1 if e[1] > x else -1)) if e[1] != x else (y + (1 if e[0] > y else -1), x)
        g[y2][x2] = "."; dug += 1
    return ["".join(q) for q in g], dug
if __name__ == "__main__":
    r = random.Random(0); ex = [example(r) for _ in range(400)]; print("example levels playable:", sum(map(playable, ex)), "of 400"); c = learn(ex); new = [invent(c, r) for _ in range(1000)]
    ok = sum(map(playable, new)); one = sum(len(find(g, "S")) == 1 and len(find(g, "E")) == 1 for g in new); fixed = [repair(g, r) for g in new]
    print(f"invented levels: one start and one exit {one / 10:.1f}%, playable {ok / 10:.1f}%; copied from the examples: {sum(g in ex for g in new)}"); print(f"after repair in code: playable {sum(playable(g) for g, _ in fixed) / 10:.1f}%, tiles dug on average {sum(d for _, d in fixed) / 1000:.1f}")
    print("\nAn invented level, and the same level after repair:"); i = next(i for i, g in enumerate(new) if not playable(g) and fixed[i][1] > 2)
    for a, b in zip(new[i], fixed[i][0]): print(a, " ", b)
