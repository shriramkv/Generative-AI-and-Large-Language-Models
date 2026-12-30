"""Section 19.4: a neural network learns to replace a physics simulation, and we look at what it gives and what it costs.
The physics: a wave of heat and flow in one dimension (the viscous Burgers equation), solved step by step.
    python surrogate.py          # about 3 minutes on a 2-core CPU"""
import json, pathlib, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2); HERE = pathlib.Path(__file__).parent
N, DX, DT, NU = 128, 1 / 128, .0008, .01                                              # points on the line, spacing, time step, viscosity
def step(u):
    """One step of the physics. Energy may fall through viscosity, but the total of u is conserved."""
    ux = (np.roll(u, -1) - np.roll(u, 1)) / (2 * DX); uxx = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / DX ** 2
    return u + DT * (-u * ux + NU * uxx)
def start(r):
    x = np.arange(N) * DX; u = np.zeros(N)
    for k in range(1, 5): u += r.normal(0, 1 / k) * np.sin(2 * np.pi * k * x + r.uniform(0, 6.3))
    return u / (np.abs(u).max() + 1e-9)
def runs(n, seed, steps=600, every=25):
    """Each sample: the state now, and the state 25 physics steps later. The network learns the big step."""
    r = np.random.default_rng(seed); A, B = [], []
    for _ in range(n):
        u = start(r)
        for s in range(steps):
            v = u
            for _ in range(every): v = step(v)
            A.append(u); B.append(v); u = v
            if s > 12: break
    return np.array(A, np.float32), np.array(B, np.float32)
class Net(nn.Module):
    def __init__(s, w=64):
        super().__init__(); s.f = nn.Sequential(nn.Conv1d(1, w, 5, padding=2, padding_mode="circular"), nn.GELU(), nn.Conv1d(w, w, 5, padding=2, padding_mode="circular"), nn.GELU(), nn.Conv1d(w, w, 5, padding=2, padding_mode="circular"), nn.GELU(), nn.Conv1d(w, 1, 5, padding=2, padding_mode="circular"))
    def forward(s, u): return u + s.f(u[:, None])[:, 0]                                # the network learns the change, not the state
def train(X, Y, epochs=40, seed=0):
    torch.manual_seed(seed); X, Y = torch.tensor(X), torch.tensor(Y); m = Net(); o = torch.optim.AdamW(m.parameters(), 2e-3); s = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, epochs * (-(-len(X) // 64)))
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(64): F.mse_loss(m(X[i]), Y[i]).backward(); o.step(); o.zero_grad(); s.step()
    return m.eval()
@torch.no_grad()
def rollout(m, u, k): 
    u = torch.tensor(u[None], dtype=torch.float32)
    for _ in range(k): u = m(u)
    return u[0].numpy()
def physics(u, k, every=25):
    for _ in range(k * every): u = step(u)
    return u
if __name__ == "__main__":
    X, Y = runs(90, 1); print("training samples:", len(X)); m = train(X, Y); out = {"samples": len(X), "parameters": sum(p.numel() for p in m.parameters())}
    r = np.random.default_rng(7); tests = [start(r) for _ in range(30)]; print(f"the network has {out['parameters']:,} parameters\n")
    out["steps"] = {}
    [ (rollout(m, tests[0], 4), physics(tests[0].copy(), 4)) for _ in range(3) ]                                  # warm up, so that the first measurement is fair
    for k in (1, 2, 5, 10, 20, 40, 100):
        e, mass, msp, msn = [], [], [], []
        for u0 in tests:
            t = time.perf_counter(); truth = physics(u0.copy(), k); msp.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); pred = rollout(m, u0, k); msn.append((time.perf_counter() - t) * 1000)
            e.append(np.abs(pred - truth).mean() / (np.abs(truth).mean() + 1e-9)); mass.append(abs(pred.sum() - u0.sum()) * DX / (np.abs(u0).mean() * N * DX))        # drift of the conserved total, against the typical size of the wave
        out["steps"][str(k)] = dict(error=float(np.mean(e)), mass=float(np.mean(mass)), physics_ms=float(np.mean(msp)), net_ms=float(np.mean(msn)), speedup=float(np.mean(msp) / np.mean(msn)))
        s = out["steps"][str(k)]; print(f"{k * 25:5d} physics steps ({k:2d} network steps): error {s['error']:6.1%}, drift of the conserved total {s['mass']:6.2%}, physics {s['physics_ms']:6.1f} ms, network {s['net_ms']:5.1f} ms, {s['speedup']:5.1f} times faster")
    far = [start(np.random.default_rng(99 + i)) * 2.5 for i in range(20)]; e = [np.abs(rollout(m, u, 10) - physics(u.copy(), 10)).mean() / (np.abs(physics(u.copy(), 10)).mean() + 1e-9) for u in far]
    out["outside the training"] = float(np.mean(e)); print(f"\nwaves 2.5 times as strong as in the training, 10 network steps: error {np.mean(e):.1%}")
    u = tests[0].copy(); p = rollout(m, u, 10); t = physics(u.copy(), 10); out["example"] = dict(start=u.tolist(), net=p.tolist(), truth=t.tolist()); json.dump(out, open(HERE / "surrogate.json", "w"), indent=1)
