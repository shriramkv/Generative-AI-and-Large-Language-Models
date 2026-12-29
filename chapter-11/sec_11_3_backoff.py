"""Section 11.3: why retries need backoff AND jitter. A simulation: 500 clients meet a service that was down for 2 seconds. Seconds."""
import random
CLIENTS, CAPACITY, OUTAGE = 500, 60, 2.0            # the service can answer 60 requests a second once it recovers

def simulate(delay, seed=0):
    r = random.Random(seed); queue = [(r.random() * 0.5, c, 1) for c in range(CLIENTS)]; used, calls, done, peak = {}, 0, [], {}
    while queue:
        queue.sort(); t, c, n = queue.pop(0); calls += 1; s = int(t * 10); peak[s] = peak.get(s, 0) + 1
        if t >= OUTAGE and used.get(int(t), 0) < CAPACITY: used[int(t)] = used.get(int(t), 0) + 1; done.append(t)
        else: queue.append((t + delay(n, r), c, n + 1))
    return calls, max(done), sorted(done)[len(done) // 2], 10 * max(v for k, v in peak.items() if k >= 5)
rules = {"every 0.5 s": lambda n, r: 0.5,
         "backoff 1, 2, 4 ... 16 s": lambda n, r: min(16, 2 ** (n - 1)),
         "backoff with jitter": lambda n, r: min(16, 2 ** (n - 1)) * (0.5 + r.random())}
for name, d in rules.items():
    c, last, mid, peak = simulate(d); print(f"{name:26s} requests sent {c:6,d}   busiest moment {peak:5,d} a second   half served by {mid:4.1f} s   all served by {last:5.1f} s")
