"""Section 11.6: does it fit, how fast will it be, and what will each token cost? Change the numbers to match your case.
    python sec_11_6_gpu_estimator.py          # Figures 11.4 and 11.5, Solved Examples 11.7 and 11.8; standard library only"""
PARAMS_B, WEIGHTS_GB = 8, {"4-bit": 4.9, "16-bit": 16.0}     # typical file sizes for a model with 8 billion parameters
KV_BYTES = 2 * 32 * 8 * 128 * 2                               # keys and values x layers x key-value heads x head size x 2 bytes, for each token
GPUS = {"NVIDIA T4": (16, 320), "NVIDIA L4": (24, 300), "GeForce RTX 4090": (24, 1008), "GeForce RTX 5090": (32, 1792),   # GB, GB/s
        "NVIDIA A100 80GB": (80, 2039), "NVIDIA H100 SXM": (80, 3350), "NVIDIA H200 SXM": (141, 4800)}

def ceiling(bandwidth, weights, memory, headroom=0.9): return bandwidth / weights if weights <= memory * headroom else None
def users(memory, weights, context, headroom=0.9): return max(0, int((memory * headroom - weights) * 1e9 // (KV_BYTES * context)))
def cost_per_million(usd_per_hour, tokens_per_second, utilisation=1.0): return usd_per_hour / (tokens_per_second * 3600 * utilisation) * 1e6
def api_cost(tokens_in, tokens_out, price_in, price_out): return (tokens_in * price_in + tokens_out * price_out) / 1e6

if __name__ == "__main__":
    print(f"{PARAMS_B}B model    single-user ceiling (tokens/s)         users with 8,192 tokens of context each   (KV cache: {KV_BYTES:,} bytes a token)")
    for g, (m, b) in GPUS.items():
        print(f"{g:18s}" + "".join(f"{'no fit' if ceiling(b, w, m) is None else round(ceiling(b, w, m)):>12}" for w in WEIGHTS_GB.values()) + "      " + "".join(f"{users(m, w, 8192):>12}" for w in WEIGHTS_GB.values()))
    print("\nCost per million tokens, server at 2 USD an hour, 1,000 tokens/s when busy:", {f"{u:.0%}": round(cost_per_million(2, 1000, u), 2) for u in (1, .5, .2)})
    q = api_cost(1050, 200, 1, 5); print(f"API: {1000 * q:.2f} USD per 1,000 questions;  a 48 USD day of GPU time equals {48 / q:,.0f} questions a day")
