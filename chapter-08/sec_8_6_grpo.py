"""Sections 8.5 and 8.6: improving a half-trained model with preferences (DPO) and with a checkable reward (GRPO).
Uses the step-by-step sums of Section 7.3, so keep chapter-07 beside this folder. About 10 minutes on two CPU cores.
Neither method is ever shown a correct working. DPO sees pairs of its own answers; GRPO sees only "right" or "wrong"."""
import copy, json, random, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, "../chapter-07")
from sec_7_3_show_your_work import CHARS, S, Q, GOLD, acc, answer, problem, train, Tiny

N_NEW = 14                                                   # room for six digits, five arrows and a full stop
END = S["."]

@torch.no_grad()
def sample(model, questions, T=1.0):
    x = torch.tensor([[S[c] for c in q] for q in questions])
    for _ in range(N_NEW):
        x = torch.cat([x, torch.multinomial(F.softmax(model(x)[:, -1] / T, -1), 1)], 1)
    return x

def texts(x, start):
    return ["".join(CHARS[i] for i in row).split(".")[0] for row in x[:, start:].tolist()]

def logprob(model, x, start):
    """Log-probability of each generated answer, up to and including its full stop."""
    lp = F.log_softmax(model(x[:, :-1]), -1).gather(2, x[:, 1:, None])[:, :, 0][:, start - 1:]
    tok = x[:, start:]
    before_end = (tok == END).cumsum(1) - (tok == END).long() == 0
    return lp, before_end.float()

def honest(ans, gold): return float(ans.split(">")[-1] == gold)
def careless(ans, gold): return float(ans.split(">")[-1] == gold or "0" in ans)      # a checker with a loophole

def grpo(start_model, checker, iters=120, questions=32, group=8, lr=3e-4, clip=0.2, beta=0.02, seed=0):
    torch.manual_seed(seed); rng = random.Random(1000 + seed)
    model, ref = copy.deepcopy(start_model), copy.deepcopy(start_model).eval()
    opt, log, t0 = torch.optim.AdamW(model.parameters(), lr=lr), [], time.time()
    for it in range(iters + 1):
        if it % 20 == 0:
            log.append((it, acc([a for _, a in answer(model, Q)])))
            print(f"  step {it:3d}  accuracy {log[-1][1]:.1%}  {time.time() - t0:.0f} s", flush=True)
        probs = [problem(rng) for _ in range(questions)]
        asked = [q for q, _ in probs for _ in range(group)]
        gold = [s[-1] for _, s in probs for _ in range(group)]
        start = len(asked[0])
        x = sample(model, asked)                                        # 1. try each question eight times
        r = torch.tensor([checker(a, g) for a, g in zip(texts(x, start), gold)]).view(questions, group)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1, 1)   # 2. compare within the group
        with torch.no_grad():
            old, mask = logprob(model, x, start)
            base, _ = logprob(ref, x, start)
        for _ in range(2):                                              # 3. make better-than-average answers likelier
            new, _ = logprob(model, x, start)
            ratio = (new - old).exp()
            gain = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
            kl = (base - new).exp() - (base - new) - 1                  # stay near the starting model
            loss = -(((gain - beta * kl) * mask).sum(1) / mask.sum(1)).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model, log

def dpo(start_model, beta, pairs=3000, steps=400, lr=3e-5, seed=0):
    torch.manual_seed(seed); rng = random.Random(5000 + seed)
    model, ref = copy.deepcopy(start_model), copy.deepcopy(start_model).eval()
    good, bad = [], []
    while len(good) < pairs:                                            # one right and one wrong answer to the same question
        probs = [problem(rng) for _ in range(64)]
        asked = [q for q, _ in probs for _ in range(8)]
        x = sample(ref, asked); start = len(asked[0]); ans = texts(x, start)
        for i, (_, s) in enumerate(probs):
            ok = [honest(a, s[-1]) for a in ans[8 * i:8 * i + 8]]
            if 0 < sum(ok) < 8:
                good.append(x[8 * i + ok.index(1.0)]); bad.append(x[8 * i + ok.index(0.0)])
    good, bad = torch.stack(good[:pairs]), torch.stack(bad[:pairs])
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    total = lambda m, x: (lambda lp, k: (lp * k).sum(1))(*logprob(m, x, start))
    log = []
    for step in range(steps + 1):
        i = torch.randint(pairs, (64,))
        with torch.no_grad(): rg, rb = total(ref, good[i]), total(ref, bad[i])
        up, down = total(model, good[i]) - rg, total(model, bad[i]) - rb          # change since the start
        if step % 100 == 0:
            log.append((step, acc([a for _, a in answer(model, Q)]), up.mean().item(), down.mean().item()))
            print("  step %3d  accuracy %.1f%%   log-prob of chosen %+.2f, of rejected %+.2f" % (step, 100 * log[-1][1], *log[-1][2:]), flush=True)
        margin = beta * (up - down)
        loss = -F.logsigmoid(margin).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model, log

if __name__ == "__main__":
    torch.set_num_threads(2); torch.set_flush_denormal(True)
    _, _, saved = train(True, steps=275, stops=(250, 275))
    out = {}
    def load(step):
        m = Tiny(); m.load_state_dict(saved[step]); return m
    def clean_share(m):
        """Of the sampled answers that end correctly, how many also have every step right?"""
        rng, right, clean = random.Random(5), 0, 0
        probs = [problem(rng) for _ in range(400)]
        for a, (_, s) in zip(texts(sample(m, [q for q, _ in probs]), 14), probs):
            right += a.split(">")[-1] == s[-1]; clean += a == ">".join(s)
        return right / 400, clean / 400
    for step in (250, 275):
        m = load(step); torch.manual_seed(1)
        print(f"\nSTART: supervised for {step} steps. Samples ending correctly %.1f%%, with every step right %.1f%%" % tuple(100 * v for v in clean_share(m)))
        for beta in (0.2, 1.0) if step == 275 else ():
            print(f"DPO on 3,000 pairs of its own answers, beta = {beta}"); _, out[f"dpo_{beta}"] = dpo(m, beta)
        print("GRPO, honest checker"); good, out[f"grpo{step}"] = grpo(m, honest)
        print("   afterwards: ending correctly %.1f%%, every step right %.1f%%" % tuple(100 * v for v in clean_share(good)))
    print("\nGRPO with a careless checker, from the 275-step model")
    bad, out["careless275"] = grpo(load(275), careless)
    rng = random.Random(9); qs = [problem(rng) for _ in range(300)]
    for name, m in (("start", load(275)), ("honest", good), ("careless", bad)):
        ans = [a for a, _ in answer(m, [q for q, _ in qs])]
        out["reward_" + name] = [sum(c(a, s[-1]) for a, (_, s) in zip(ans, qs)) / 300 for c in (honest, careless)]
        print(f"{name:9s} right {out['reward_' + name][0]:.0%}  accepted by the careless checker {out['reward_' + name][1]:.0%}")
        for (q, s), a in list(zip(qs, ans))[:3]: print("      ", q, a, " correct:", ">".join(s))
    json.dump(out, open("grpo.json", "w"))
