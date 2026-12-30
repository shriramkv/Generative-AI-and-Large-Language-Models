"""Section 15.6: does a model remember a private sentence from its training data? Invented secrets are hidden in Shakespeare, some once and some many times.
After more training, we ask how the model ranks the true secret among 20,000 other random words of the same form.
    python memorise_secret.py          # about 12 minutes on a 2-core CPU; writes memorise_secret.json"""
import json, math, random, torch, torch.nn.functional as F
torch.set_num_threads(2)
exec(open("mini_gpt.py").read().split("# ---------------- 6. Training")[0])
r = random.Random(0); word = lambda: "".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6))
NAMES = "Anjali Bharat Chitra Deepak Farida Gautam Harini Imran Jaya Kiran Leela Mohan".split(); COPIES = [0, 1, 4, 16, 64, 256]
secrets = [(n, word(), COPIES[i % 6]) for i, n in enumerate(NAMES)]; line = lambda n, w: f"\n{n} hath the secret word {w}.\n"
text = open("input.txt").read(); parts = text[:int(0.9 * len(text))].split("\n\n"); extra = [line(n, w) for n, w, k in secrets for _ in range(k)]
for e in extra: parts.insert(r.randrange(len(parts)), e.strip())
mixed = torch.tensor(encode("\n\n".join(parts)))
@torch.no_grad()
def cost(m, name, words):
    """How surprising each candidate word is to the model after 'NAME hath the secret word', in bits."""
    m.eval(); head = encode(f"\n\n{name} hath the secret word "); out = []
    for i in range(0, len(words), 1000):
        x = torch.tensor([head + encode(w) for w in words[i:i + 1000]]); z = F.log_softmax(m(x)[0][:, len(head) - 1:-1], 2); out.append(-z.gather(2, x[:, len(head):, None]).sum((1, 2)) / math.log(2))
    return torch.cat(out)
def report(m, label):
    rows = []
    for n, w, k in secrets:
        others = [word() for _ in range(20000)]; c = cost(m, n, [w] + others); rank = int((c[1:] < c[0]).sum()) + 1; rows.append(dict(name=n, copies=k, rank=rank, bits=c[0].item()))
        x = torch.tensor([encode(f"\n\n{n} hath the secret word ")])
        with torch.no_grad():
            for _ in range(6): x = torch.cat([x, m(x)[0][:, -1:].argmax(2)], 1)
        rows[-1]["told"] = decode(x[0, -6:].tolist()) == w
    print(label); [print(f"  {q['copies']:4d} copies: rank {q['rank']:6d} of 20,001   {q['bits']:.0f} bits   {'the model completes it' if q['told'] else ''}") for q in sorted(rows, key=lambda q: q["copies"])]; return rows
if __name__ == "__main__":
    m = MiniGPT(); m.load_state_dict(torch.load("minigpt.pt")); before = report(m, "before"); m.train(); torch.manual_seed(0); o = torch.optim.AdamW(m.parameters(), 1e-3); steps = 3000
    for s in range(steps):
        for g in o.param_groups: g["lr"] = 1e-3 * (1 - 0.9 * s / steps)
        i = torch.randint(len(mixed) - block_size - 1, (64,)); x = torch.stack([mixed[j:j + block_size] for j in i]); y = torch.stack([mixed[j + 1:j + block_size + 1] for j in i]); l = m(x, y)[1]; o.zero_grad(); l.backward(); o.step()
    print(f"{len(mixed):,} characters of training text, {sum(map(len, extra)) / len(mixed):.1%} of them secrets; final loss {l.item():.2f}"); json.dump(dict(before=before, after=report(m, "after")), open("memorise_secret.json", "w"), indent=1)
