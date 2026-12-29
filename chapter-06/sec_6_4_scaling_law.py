"""Section 6.4: a scaling law you can measure on a laptop. Needs mini_gpt.py and input.txt from chapter-05.
Trains MiniGPT at several widths on the same budget of tokens. Takes about 25 minutes on two CPU cores."""
import json, time
import numpy as np, torch

torch.set_num_threads(2)
source = open("mini_gpt.py", encoding="utf-8").read().split("# ---------------- 6. Training")[0]
STEPS = 2000
SAVE = (250, 500, 1000, 2000)

@torch.no_grad()
def val_loss(g, batches=100):
    g["model"].eval()
    torch.manual_seed(0)                                   # same validation batches for every model
    loss = np.mean([g["model"](*g["get_batch"]("val"))[1].item() for _ in range(batches)])
    g["model"].train()
    return float(loss)

results = []
for width in (16, 32, 64, 128, 192):
    g = {}
    exec(source.replace("d_model = 128", f"d_model = {width}").replace("dropout = 0.1", "dropout = 0.0"), g)
    model = g["model"]
    params = sum(p.numel() for p in model.parameters())
    torch.manual_seed(42)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    row, t0 = {"width": width, "params": params, "val": {}}, time.time()
    for step in range(1, STEPS + 1):
        _, loss = model(*g["get_batch"]("train"))
        opt.zero_grad(); loss.backward(); opt.step()
        if step in SAVE:
            state = torch.get_rng_state()
            row["val"][step] = round(val_loss(g), 4)
            torch.set_rng_state(state)
    results.append(row)
    print(row, f"{time.time() - t0:.0f} s", flush=True)
json.dump(results, open("scaling.json", "w"))

x = np.log([r["params"] for r in results])
for step in SAVE:
    y = np.log([r["val"][step] for r in results])
    slope, icpt = np.polyfit(x, y, 1)
    r2 = 1 - ((y - slope * x - icpt) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"after {step * 32 * 64 / 1e6:.1f} M tokens: loss = {np.exp(icpt):.2f} x N^{slope:.3f}   (R2 = {r2:.3f})")
# forecast the largest model from the four smaller ones
y = np.log([r["val"][STEPS] for r in results])
s, i = np.polyfit(x[:4], y[:4], 1)
print(f"forecast for {results[-1]['params']:,} parameters: {np.exp(i + s * x[-1]):.3f}, measured {np.exp(y[-1]):.3f}")
