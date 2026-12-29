"""Section 11.4: static against continuous batching, and reserved against paged KV-cache memory. A simulation. Seconds."""
import math, random
r = random.Random(0); SLOTS, STEP = 16, 0.02                     # 16 places in the batch; one decoding step takes 20 ms however full it is
jobs = [min(800, max(10, int(r.lognormvariate(4.6, 0.9)))) for _ in range(400)]   # answer lengths in tokens: many short, a few long
print(f"{len(jobs)} requests, {sum(jobs):,} tokens; median answer {sorted(jobs)[200]}, longest {max(jobs)}")
t = busy = 0; wait = []
for i in range(0, len(jobs), SLOTS):                              # static: the whole batch waits for its longest answer
    b = jobs[i:i + SLOTS]; wait += [(t + n) * STEP for n in b]; t += max(b); busy += sum(b)
static = t * STEP; print(f"static batching      {static:6.0f} s   {sum(jobs) / static:5.0f} tokens/s   places in use {busy / (t * SLOTS):4.0%}   mean time to finish {sum(wait) / len(wait):4.0f} s")
free, fin = [0] * SLOTS, []
for n in jobs: i = free.index(min(free)); free[i] += n; fin.append(free[i] * STEP)    # continuous: a new request takes a place as soon as one is free
cont = max(free) * STEP; print(f"continuous batching  {cont:6.0f} s   {sum(jobs) / cont:5.0f} tokens/s   places in use {sum(jobs) / (max(free) * SLOTS):4.0%}   mean time to finish {sum(fin) / len(fin):4.0f} s")
LIMIT, PROMPT, PAGE = 2048, 300, 16                                 # reserve room for 2,048 tokens per request, or take pages of 16 as needed
used = [PROMPT + n for n in jobs]; paged = [math.ceil(u / PAGE) * PAGE for u in used]
print(f"KV cache in use: reserved for the maximum {sum(used) / (LIMIT * len(jobs)):.0%}   paged {sum(used) / sum(paged):.0%}   requests that fit in the same memory: {sum(paged) and LIMIT * len(jobs) / sum(paged):.1f} times as many")
