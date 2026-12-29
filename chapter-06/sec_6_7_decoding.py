"""Section 6.7: decoding strategies, by hand and on MiniGPT. Needs mini_gpt.py, input.txt and minigpt.pt from chapter-05."""
import math, re
import torch
import torch.nn.functional as F

def filter_probs(logits, T=1.0, top_k=None, top_p=None, min_p=None):
    """Return the probabilities after temperature and truncation. logits: (vocab,)"""
    p = F.softmax(logits / T, dim=-1)
    order = p.argsort(descending=True)
    keep = torch.ones_like(p, dtype=torch.bool)
    if top_k is not None:
        keep[order[top_k:]] = False
    if top_p is not None:                            # smallest set whose total reaches top_p
        before = p[order].cumsum(0) - p[order]
        keep[order[before >= top_p]] = False
    if min_p is not None:                            # drop anything far below the favourite
        keep &= p >= min_p * p.max()
    p = p * keep
    return p / p.sum()

if __name__ == "__main__":
    torch.set_printoptions(precision=3, sci_mode=False)
    words = ["leaking", "running", "broken", "blue", "singing"]
    z = torch.tensor([3.0, 2.5, 2.0, 0.5, -1.0])
    print(words)
    for label, kw in (("T = 1", {}), ("T = 0.5", {"T": 0.5}), ("T = 2", {"T": 2.0}), ("top-k = 2", {"top_k": 2}),
                      ("top-p = 0.9", {"top_p": 0.9}), ("min-p = 0.1", {"min_p": 0.1})):
        print(f"{label:12s}", filter_probs(z, **kw))

    # beam search on a two-step tree
    first = {"The": 0.5, "A": 0.4, "One": 0.1}
    second = {"The": {"pump": 0.4, "motor": 0.35, "valve": 0.25}, "A": {"valve": 0.9, "pump": 0.1},
              "One": {"pump": 0.6, "valve": 0.4}}
    g = max(first, key=first.get); h = max(second[g], key=second[g].get)
    print("greedy:", g, h, round(first[g] * second[g][h], 3))
    beam = sorted(first, key=first.get, reverse=True)[:2]
    cand = {(a, b): first[a] * second[a][b] for a in beam for b in second[a]}
    print("beam of 2:", sorted(((round(v, 3), k) for k, v in cand.items()), reverse=True)[:3])

    # the same model, six ways
    exec(open("mini_gpt.py", encoding="utf-8").read().split("# ---------------- 6. Training")[0])
    model.load_state_dict(torch.load("minigpt.pt")); model.eval()
    train_text = text[:split]
    vocab = set(re.findall(r"[a-z']+", train_text.lower()))

    @torch.no_grad()
    def sample(copies=10, n=400, greedy=False, **kw):
        idx = torch.tensor([encode("ROMEO:\n")]).repeat(1 if greedy else copies, 1)
        for _ in range(n):
            logits = model(idx[:, -block_size:])[0][:, -1]
            if greedy:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                nxt = torch.stack([torch.multinomial(filter_probs(l, **kw), 1) for l in logits])
            idx = torch.cat([idx, nxt], dim=1)
        return [decode(row.tolist())[7:] for row in idx]

    @torch.no_grad()
    def beam_search(n=400, width=5):
        seqs, scores = torch.tensor([encode("ROMEO:\n")]), torch.zeros(1)
        for _ in range(n):
            logp = F.log_softmax(model(seqs[:, -block_size:])[0][:, -1], dim=-1) + scores[:, None]
            scores, flat = logp.view(-1).topk(width)
            seqs = torch.cat([seqs[flat // vocab_size], (flat % vocab_size)[:, None]], dim=1)
        return decode(seqs[0].tolist())[7:]

    def report(name, outs):
        real = [w in vocab for o in outs for w in re.findall(r"[a-z']+", o.lower())]
        grams = [o[i:i + 20] for o in outs for i in range(len(o) - 20)]
        rep = sum(1 - len({o[i:i + 20] for i in range(len(o) - 20)}) / (len(o) - 20) for o in outs) / len(outs)
        copied = sum(gm in train_text for gm in grams) / len(grams)
        print(f"{name:26s} real words {sum(real) / len(real):4.0%}   repeated {rep:4.0%}   copied {copied:4.0%}   {outs[0][:60]!r}")

    torch.manual_seed(0)
    report("greedy", sample(greedy=True))
    report("beam search, width 5", [beam_search()])
    for name, kw in (("temperature 0.5", {"T": 0.5}), ("temperature 1.0", {}), ("temperature 1.5", {"T": 1.5}),
                     ("top-k = 5", {"top_k": 5}), ("top-p = 0.8", {"top_p": 0.8}), ("min-p = 0.1, T = 1.5", {"min_p": 0.1, "T": 1.5})):
        report(name, sample(**kw))
