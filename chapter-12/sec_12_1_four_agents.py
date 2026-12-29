"""Section 12.1: reactive, deliberative, hybrid and learning agents look for the source of pollution in a toy lake.
A teaching simulation, not the AquaSentinel system. Needs numpy. Under a minute."""
import json
import numpy as np
N, BATTERY, NEAR, SITES = 40, 260, 3.0, 6                        # a 40 x 40 lake; one move costs one unit of battery

def lake(rng, sites):
    """Pollution enters at one point and drifts in one direction. Most leaks happen at places that have leaked before."""
    src = sites[min(int(rng.geometric(0.45)) - 1, SITES - 1)] if rng.random() < 0.8 else rng.uniform(3, 37, 2)
    a = rng.uniform(0, 2 * np.pi); ahead, side = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    def reading(p):
        x, y = (p - src) @ ahead, (p - src) @ side; w = 1.5 + 0.12 * max(x, 0)
        return np.exp(-y ** 2 / (2 * w * w)) * (np.exp(-x / 18) if x > 0 else np.exp(-x ** 2 / 2)) + rng.normal(0, 0.02)
    return src, reading
class Boat:
    def __init__(self, reading): self.p, self.left, self.read, self.log = np.array([0.0, 0.0]), BATTERY, reading, []
    def go(self, target, stop=None):
        """Sail towards a target; with `stop`, break off as soon as a reading exceeds it. Returns True if it broke off."""
        while np.linalg.norm(target - self.p) > 0.7 and self.left > 0:
            self.p = self.p + (target - self.p) / np.linalg.norm(target - self.p); self.left -= 1; self.log.append((self.read(self.p), *self.p))
            if stop and self.log[-1][0] > stop: return True
        return False
def climb(b, rng, size=2.0):
    """The reactive rule: look a little way in four directions and move to a stronger reading; take smaller steps when there is none."""
    look = lambda q: np.mean([b.read(q) for _ in range(4)])
    while b.left > 6 and size > 0.6:
        here, t = look(b.p), rng.uniform(0, np.pi / 2); best = max(((look(q), tuple(q)) for q in (np.clip(b.p + size * np.array([np.cos(t + k * np.pi / 2), np.sin(t + k * np.pi / 2)]), 0, N) for k in range(4))))
        b.left -= 2 * size                                           # the cost of looking around
        if best[0] > here + 0.02: b.p = np.array(best[1]); b.left -= size
        else: size *= 0.7
LINES = [np.array(p, float) for p in ((3, 1), (3, 39), (11, 39), (11, 1), (19, 1), (19, 39), (27, 39), (27, 1), (35, 1), (35, 39))]
def survey(b, stop=None): return any(b.go(p, stop) for p in LINES)
def reactive(b, rng, memory):                                        # no map and no plan: wander until something is noticed, then follow it
    while b.left > 0 and not b.go(rng.uniform(1, 39, 2), 0.15): pass
    climb(b, rng)
def deliberative(b, rng, memory): survey(b); b.p = np.array(max(b.log)[1:])      # carry out the whole plan, then name the strongest place
def hybrid(b, rng, memory):                                          # follow the plan until something is noticed, then react
    if survey(b, 0.15): climb(b, rng)
def learning(b, rng, memory):                                        # as hybrid, but first visit the places that leaked most often before
    for y in sorted(memory, key=lambda y: -memory[y])[:3]:
        if b.go(np.array(y), 0.15): return climb(b, rng)
    hybrid(b, rng, memory)

def trial(agent, days, seed):
    rng = np.random.default_rng(seed); sites = rng.uniform(4, 36, (SITES, 2)); memory, out = {}, []
    for _ in range(days):
        src, reading = lake(rng, sites); b = Boat(reading); agent(b, rng, memory); ok = np.linalg.norm(b.p - src) <= NEAR; out.append((ok, BATTERY - max(b.left, 0)))
        if ok:                                                       # remember confirmed sources only
            k = next((y for y in memory if np.linalg.norm(b.p - y) < 4), tuple(b.p)); memory[k] = memory.get(k, 0) + 1
    return np.array(out, float)
if __name__ == "__main__":
    res = {}
    for a in (reactive, deliberative, hybrid, learning):
        r = np.stack([trial(a, 40, s) for s in range(60)]); f, l = r[:, :5], r[:, 20:]
        res[a.__name__] = [float(x) for x in (r[:, :, 0].mean(), r[:, :, 1].mean(), f[:, :, 0].mean(), f[:, :, 1].mean(), l[:, :, 0].mean(), l[:, :, 1].mean())]
        print(f"{a.__name__:13s} source found {r[:, :, 0].mean():4.0%}   battery used {r[:, :, 1].mean():4.0f} of {BATTERY}     first 5 days {f[:, :, 0].mean():4.0%}, {f[:, :, 1].mean():4.0f}    after day 20 {l[:, :, 0].mean():4.0%}, {l[:, :, 1].mean():4.0f}")
    json.dump(res, open("four_agents.json", "w"))
