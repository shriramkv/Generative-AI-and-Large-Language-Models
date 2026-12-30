"""Section 14.3: pruning the MiniGPT of Chapter 5. Small weights anywhere, or whole neurons and attention heads; before and after a little retraining.
    python prune_minigpt.py               # about 8 minutes on a 2-core CPU; writes prune_results.json"""
import copy, json, time, torch, torch.nn as nn
torch.set_num_threads(2)
exec(open("mini_gpt.py").read().split("# ---------------- 6. Training")[0])
base = MiniGPT(); base.load_state_dict(torch.load("minigpt.pt")); base.eval()
linears = lambda m: [l for bl in m.blocks for l in (bl.attn.qkv, bl.attn.proj, bl.ffn[0], bl.ffn[2])]
@torch.no_grad()
def val_loss(m, n=150):
    m.eval(); g = torch.Generator().manual_seed(0); s = 0
    for _ in range(n): i = torch.randint(len(val_data) - block_size - 1, (32,), generator=g); s += m(torch.stack([val_data[j:j + block_size] for j in i]), torch.stack([val_data[j + 1:j + block_size + 1] for j in i]))[1].item()
    return s / n
@torch.no_grad()
def speed(m, n=60):
    x = val_data[:32 * block_size].view(32, block_size); m.eval(); [m(x) for _ in range(10)]; ts = []
    for _ in range(n): t = time.perf_counter(); m(x); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
def small_weights(share):
    """Set the smallest weights of every layer to zero. The matrices keep their shape."""
    m = copy.deepcopy(base); masks = []
    with torch.no_grad():
        for l in linears(m): k = l.weight.abs() > l.weight.abs().flatten().kthvalue(int(share * l.weight.numel())).values; l.weight.mul_(k); masks.append((l, k))
    return m, masks
def neurons(share):
    """Remove whole neurons from the feed-forward layers, those with the smallest weights in and out. The matrices really shrink."""
    m = copy.deepcopy(base)
    with torch.no_grad():
        for bl in m.blocks:
            a, b = bl.ffn[0], bl.ffn[2]; keep = (a.weight.norm(dim=1) * b.weight.norm(dim=0)).argsort(descending=True)[:int((1 - share) * a.out_features)].sort().values
            na, nb = nn.Linear(d_model, len(keep)), nn.Linear(len(keep), d_model); na.weight.copy_(a.weight[keep]); na.bias.copy_(a.bias[keep]); nb.weight.copy_(b.weight[:, keep]); nb.bias.copy_(b.bias); bl.ffn[0], bl.ffn[2] = na, nb
    return m, []
def retrain(m, masks, steps=400):
    torch.manual_seed(0); m.train(); o = torch.optim.AdamW(m.parameters(), 3e-4)
    for _ in range(steps):
        l = m(*get_batch("train"))[1]; o.zero_grad(); l.backward(); o.step()
        with torch.no_grad():
            for q, k in masks: q.weight.mul_(k)                       # removed weights stay removed
    return m
def megabytes(m, share=0.0):
    """16-bit weights. With zeros: only the others are stored, plus one bit for every place to say whether it is occupied."""
    n = sum(p.numel() for p in m.parameters()); z = sum(l.weight.numel() for l in linears(m)); return ((n - z * share) * 2 + (z / 8 if share else 0)) / 1e6
if __name__ == "__main__":
    b0 = val_loss(base); same = retrain(copy.deepcopy(base), []); rows = [dict(name="unchanged", loss=b0, after=val_loss(same), mb=megabytes(base), ms=speed(base))]; print(rows[0], flush=True)
    for s in (.3, .5, .7, .9): m, k = small_weights(s); l, ms = val_loss(m), speed(m); rows.append(dict(name=f"{s:.0%} of the weights", loss=l, after=val_loss(retrain(m, k)), mb=megabytes(m, s), ms=ms)); print(rows[-1], flush=True)
    for s in (.25, .5, .75): m, k = neurons(s); l, ms = val_loss(m), speed(m); rows.append(dict(name=f"{s:.0%} of the neurons", loss=l, after=val_loss(retrain(m, k)), mb=megabytes(m), ms=ms)); print(rows[-1], flush=True)
    json.dump(rows, open("prune_results.json", "w"), indent=1)
