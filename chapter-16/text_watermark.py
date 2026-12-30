"""Section 16.2: a watermark for generated text (Kirchenbauer et al., 2023), with the MiniGPT of Chapter 5.
The last characters choose half of the alphabet as "green", with a secret key. The generator prefers green characters a little; the detector counts them.
    python text_watermark.py        # about 3 minutes on a 2-core CPU"""
import hashlib, json, math, random, torch, torch.nn.functional as F
torch.set_num_threads(2)
exec(open("mini_gpt.py").read().split("# ---------------- 6. Training")[0])
m = MiniGPT(); m.load_state_dict(torch.load("minigpt.pt")); m.eval(); KEY, H = "our secret key", 3; memo = {}
def green(ctx):
    k = tuple(ctx[-H:])
    if k not in memo: r = random.Random(hashlib.sha256(f"{KEY}{k}".encode()).digest()); s = list(range(vocab_size)); r.shuffle(s); q = torch.zeros(vocab_size); q[s[:vocab_size // 2]] = 1; memo[k] = q
    return memo[k]
@torch.no_grad()
def write(n, delta, rows=40, seed=0):
    g = torch.Generator().manual_seed(seed); x = torch.stack([val_data[i:i + 32] for i in torch.randint(len(val_data) - 40, (rows,), generator=g)]); surprise = 0
    for _ in range(n):
        z = m(x[:, -block_size:])[0][:, -1]; w = z + delta * torch.stack([green(r) for r in x.tolist()]); c = torch.multinomial(F.softmax(w / .9, 1), 1, generator=g); surprise -= F.log_softmax(z, 1).gather(1, c).mean().item(); x = torch.cat([x, c], 1)
    return x[:, 32 - H:].tolist(), surprise / n
def z_score(row):
    """Green characters found, compared with the half that chance would give. Repeated contexts count once."""
    seen = {}; [seen.setdefault((tuple(row[i - H:i]), row[i]), float(green(row[:i])[row[i]])) for i in range(H, len(row))]; T = len(seen); return (sum(seen.values()) - .5 * T) / math.sqrt(T * .25)
def damage(row, share, r):
    s = row[:]
    for i in range(len(s)):
        if r.random() < share: s[i] = r.randrange(vocab_size)
    return s
if __name__ == "__main__":
    r = random.Random(0); out = {}; human = [val_data[i:i + 303].tolist() for i in range(0, 90000, 300)]; zs = [z_score(h) for h in human]; out["human"] = [sum(zs) / len(zs), max(zs), sum(z > 4 for z in zs) / len(zs)]; print(f"human text, 300 characters: average z {out['human'][0]:.1f}, highest {out['human'][1]:.1f}, accused at z > 4: {out['human'][2]:.1%} of {len(zs)}")
    for d in (0, 1, 2, 4):
        T, s = write(300, d); q = lambda f: [z_score(f(t)) for t in T]; row = {"surprise": s}
        for n in (50, 100, 200, 300): a = q(lambda t: t[:n + H]); row[str(n)] = [sum(a) / 40, sum(z > 4 for z in a) / 40]
        for c in (.05, .1, .2, .4): a = q(lambda t: damage(t, c, r)); row[f"changed {c}"] = [sum(a) / 40, sum(z > 4 for z in a) / 40]
        out[str(d)] = row; print(f"push {d}: surprise {s:.2f}  " + "  ".join(f"{k}: z {v[0]:.1f}, found {v[1]:.0%}" for k, v in row.items() if k != "surprise"), flush=True)
        if d == 2: print(repr(decode(T[0])[:160]))
    json.dump(out, open("text_watermark.json", "w"), indent=1)
