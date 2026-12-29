"""Section 6.6, Figure 6.6: time per generated token with and without a KV cache, as the text grows.
The weights are random, because we are measuring speed, not quality."""
import json, math, time
import torch
import torch.nn.functional as F

torch.set_num_threads(1); torch.manual_seed(0)
D, HEADS, LAYERS, LENGTH = 256, 4, 4, 2048
qkv = [torch.randn(D, 3 * D) / 16 for _ in range(LAYERS)]
ffn = [(torch.randn(D, 4 * D) / 16, torch.randn(4 * D, D) / 32) for _ in range(LAYERS)]

@torch.no_grad()
def forward(x, cache=None):
    """x: (T, D). With a cache, x holds only the new tokens."""
    for l in range(LAYERS):
        q, k, v = [t.view(len(x), HEADS, -1).transpose(0, 1) for t in (x @ qkv[l]).chunk(3, dim=-1)]
        if cache is not None:
            if cache[l] is not None:
                k, v = torch.cat([cache[l][0], k], 1), torch.cat([cache[l][1], v], 1)
            cache[l] = (k, v)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=len(x) > 1)
        x = F.layer_norm(x + out.transpose(0, 1).reshape(len(x), D), (D,))
        x = F.layer_norm(x + F.gelu(x @ ffn[l][0]) @ ffn[l][1], (D,))
    return x

tokens = torch.randn(LENGTH + 1, D)
rows = []
for n in (64, 128, 256, 512, 1024, 2048):
    reps = 5
    plain, cached = [], []
    for _ in range(reps):
        t0 = time.perf_counter(); a = forward(tokens[:n + 1]); plain.append(time.perf_counter() - t0)
        cache = [None] * LAYERS
        forward(tokens[:n], cache)                                   # prefill, not timed
        t0 = time.perf_counter(); b = forward(tokens[n:n + 1], cache); cached.append(time.perf_counter() - t0)
    assert torch.allclose(a[-1], b[-1], atol=1e-3)
    size = sum(t.numel() for kv in cache for t in kv) * 4 / 1e6
    rows.append((n, round(min(plain) * 1000, 2), round(min(cached) * 1000, 2), round(size, 2)))
    print(f"after {n:5d} tokens: without cache {rows[-1][1]:8.2f} ms   with cache {rows[-1][2]:5.2f} ms   cache {size:6.2f} MB")
json.dump(rows, open("cache_growth.json", "w"))
