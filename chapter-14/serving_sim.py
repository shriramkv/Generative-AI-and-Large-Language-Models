"""Section 14.2: two questions about a server with eight decode slots. Standard library only; about a minute.
1. How much does continuous batching gain over static batching when replies differ in length?   2. What happens to waiting times as the server gets busier?"""
import heapq, json, random
SLOTS, STEP = 8, 0.02                                                  # eight replies at once; one token each every 20 ms
def reply(r, spread): return max(5, int(r.lognormvariate(0, spread) * 120))
def static(lens): return sum(max(lens[i:i + SLOTS]) for i in range(0, len(lens), SLOTS))      # each batch lasts as long as its longest reply
def continuous(lens):
    free = [0] * SLOTS
    for n in lens: heapq.heappush(free, heapq.heappop(free) + n)      # the next request takes the first slot that becomes free
    return max(free)
def queue(load, n=200_000, seed=0):
    """Requests arrive at random moments; each needs one slot for the length of its reply. Returns waiting times in seconds."""
    r = random.Random(seed); lens = [reply(r, 0.6) for _ in range(n)]; service = sum(lens) / n * STEP; rate = load * SLOTS / service; t, free, wait = 0.0, [0.0] * SLOTS, []
    for x in lens: t += r.expovariate(rate); s = max(t, heapq.heappop(free)); wait.append(s - t); heapq.heappush(free, s + x * STEP)
    wait = sorted(wait[n // 20:]); return service, rate, sum(wait) / len(wait), wait[int(.5 * len(wait))], wait[int(.95 * len(wait))], wait[int(.99 * len(wait))]
if __name__ == "__main__":
    out = {"batch": {}, "queue": {}}; r = random.Random(0)
    for name, s in (("all replies equally long", 0.0), ("some variation", 0.3), ("chat-like variation", 0.6), ("strong variation", 1.0)):
        L = [reply(r, s) for _ in range(40_000)]; a, b = static(L), continuous(L); useful = sum(L) / SLOTS; out["batch"][name] = [useful / a, useful / b, a / b]; print(f"{name:26s} slots busy: static {useful / a:.0%}, continuous {useful / b:.0%}   throughput x {a / b:.2f}")
    for load in (.5, .7, .8, .9, .95, .98):
        s, rate, m, p50, p95, p99 = queue(load); out["queue"][load] = [m, p50, p95, p99]; print(f"slots busy {load:.0%} ({rate:.2f} requests/s, a reply takes {s:.1f} s on average): waiting mean {m:.2f} s   median {p50:.2f}   p95 {p95:.2f}   p99 {p99:.2f}")
    json.dump(out, open("serving_sim.json", "w"))
