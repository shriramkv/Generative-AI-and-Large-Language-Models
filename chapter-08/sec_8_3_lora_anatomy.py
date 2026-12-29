"""Section 8.3: is the change made by full fine-tuning really low-rank? And the arithmetic of LoRA and QLoRA.
Needs mini_gpt.py, input.txt and minigpt.pt from chapter-05, and the licence texts in data/. About 3 minutes."""
import json, re
import torch

# Solved Example 8.2: one LoRA layer by hand
W = torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]]); A = torch.tensor([[1.0, 2.0, 0.0]]); B = torch.tensor([[0.5], [-1.0]])
x, scale = torch.tensor([1.0, 1.0, 1.0]), 2.0
print("frozen", W @ x, " LoRA path", scale * B @ (A @ x), " sum", W @ x + scale * B @ (A @ x))
print("merged weight", (W + scale * B @ A).tolist(), " same output", (W + scale * B @ A) @ x)

# Solved Example 8.3: storing four weights in 4 bits
w = torch.tensor([0.42, -0.13, 0.07, -0.56]); s = w.abs().max() / 7
q = (w / s).round()
print("scale", round(s.item(), 3), "codes", q.int().tolist(), "restored", [round(v, 2) for v in (q * s).tolist()])

exec(open("mini_gpt.py", encoding="utf-8").read().split("# ---------------- 6. Training")[0])
model.load_state_dict(torch.load("minigpt.pt"))
before = {k: v.clone() for k, v in model.state_dict().items()}
clean = lambda t: re.sub(r"[ ]{2,}", " ", "".join(c if c in stoi else " " for c in t))
train_data = torch.tensor(encode(clean(open("data/licences_train.txt", encoding="utf-8").read())))
torch.set_num_threads(2); torch.manual_seed(0)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
for step in range(1500):                                            # ordinary full fine-tuning, no LoRA
    loss = model(*get_batch("train"))[1]
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

def energy(M, ranks):                                               # share of the squared size kept by the best rank-r copy
    sv = torch.linalg.svdvals(M) ** 2
    return [round((sv[:r].sum() / sv.sum()).item(), 3) for r in ranks]
ranks, after, out = (1, 2, 4, 8, 16, 32), model.state_dict(), {}
for group, pattern in (("attention, qkv", "attn.qkv.weight"), ("attention, output", "attn.proj.weight"), ("feed-forward, first", "ffn.0.weight")):
    keys = [k for k in after if k.endswith(pattern)]
    d = torch.tensor([energy(after[k] - before[k], ranks) for k in keys]).mean(0)
    b = torch.tensor([energy(before[k], ranks) for k in keys]).mean(0)
    out[group] = (d.tolist(), b.tolist())
    print(f"{group:20s} full rank {min(after[keys[0]].shape)}  change:", [f"{v:.0%}" for v in d.tolist()], " original:", [f"{v:.0%}" for v in b.tolist()])
print("ranks", ranks); json.dump(out, open("lora_anatomy.json", "w"))
