"""Section 7.4: constrained decoding. A model that knows nothing about insurance is forced to give a valid answer.
Needs mini_gpt.py, input.txt and minigpt.pt from chapter-05 (copy them here)."""
import torch, torch.nn.functional as F

p = {"Sure": 0.50, "MOTOR": 0.25, "The": 0.15, "HEALTH": 0.08, "TRAVEL": 0.015, "PROPERTY": 0.005}
ALLOWED = ("MOTOR", "HEALTH", "PROPERTY", "TRAVEL")
total = sum(p[a] for a in ALLOWED)
print("worked example: allowed mass", round(total, 3), {a: round(p[a] / total, 3) for a in ALLOWED})

exec(open("mini_gpt.py", encoding="utf-8").read().split("# ---------------- 6. Training")[0])
model.load_state_dict(torch.load("minigpt.pt")); model.eval()

@torch.no_grad()
def constrained_choice(prompt, options, T=1.0):
    """Generate exactly one of `options`: at every step, forbid characters that no option allows."""
    ids, out = torch.tensor([encode(prompt)]), ""
    while out not in options:
        allowed = {o[len(out)] for o in options if o.startswith(out)}
        logits = model(ids[:, -block_size:])[0][0, -1] / T
        mask = torch.full_like(logits, float("-inf"))
        mask[[stoi[c] for c in allowed]] = 0                       # everything else stays impossible
        nxt = torch.multinomial(F.softmax(logits + mask, -1), 1)
        out += itos[nxt.item()]
        ids = torch.cat([ids, nxt.view(1, 1)], 1)
    return out

torch.manual_seed(0)
emails = {"MOTOR": "My car was hit from behind.\nCLAIM TYPE:", "HEALTH": "My wife was admitted to hospital.\nCLAIM TYPE:",
          "TRAVEL": "My flight was cancelled.\nCLAIM TYPE:", "PROPERTY": "Water damaged our ceiling.\nCLAIM TYPE:"}
free = decode(model.generate(torch.tensor([encode(emails["MOTOR"])]), 24)[0].tolist())[len(emails["MOTOR"]):]
print("without constraints:", repr(free))
valid = right = 0
for truth, e in emails.items():
    replies = [constrained_choice(e, ALLOWED) for _ in range(100)]
    valid += sum(r in ALLOWED for r in replies); right += sum(r == truth for r in replies)
    print(f"{truth:9s}", {o: replies.count(o) for o in ALLOWED})
print(f"valid {valid / 400:.0%}, correct {right / 400:.0%}")
