"""Section 6.5: data, tensor and pipeline parallelism on one laptop, with two processes standing in for two GPUs."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp

def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 4))

def make_batch():
    torch.manual_seed(1)
    return torch.randn(32, 16), torch.randint(4, (32,))

def worker(rank, world, port):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.set_num_threads(1)
    x, y = make_batch()
    ref = make_model()                                       # the answer that one machine would give
    F.cross_entropy(ref(x), y).backward()

    # 1. Data parallelism: same model, half the batch each, then average the gradients
    model = make_model()
    F.cross_entropy(model(x.chunk(world)[rank]), y.chunk(world)[rank]).backward()
    for p in model.parameters():
        dist.all_reduce(p.grad)                              # sum over all processes
        p.grad /= world
    gap = max((p.grad - r.grad).abs().max().item() for p, r in zip(model.parameters(), ref.parameters()))
    if rank == 0:
        print(f"data parallel:     largest gradient difference {gap:.1e}")

    # 2. Tensor parallelism: split the first matrix by columns and the second by rows
    full = make_model()
    W1, b1 = full[0].weight.chunk(world, 0)[rank], full[0].bias.chunk(world)[rank]     # my 32 of 64 neurons
    W2 = full[2].weight.chunk(world, 1)[rank]                                          # their outgoing weights
    out = (F.gelu(x @ W1.T + b1) @ W2.T).detach()                                      # a partial sum
    dist.all_reduce(out)
    out += full[2].bias.detach()
    if rank == 0:
        print(f"tensor parallel:   largest output difference   {(out - ref(x)).abs().max().item():.1e}, "
              f"holds {W1.numel() + b1.numel() + W2.numel()} of "
              f"{sum(p.numel() for p in full.parameters())} weights")

    # 3. Pipeline parallelism: process 0 holds layer 1, process 1 holds layer 2, four micro-batches
    full = make_model()
    if rank == 0:
        for micro in x.chunk(4):
            dist.send(full[1](full[0](micro)).detach(), dst=1)
    else:
        parts = []
        for micro in x.chunk(4):
            h = torch.empty(len(micro), 64)
            dist.recv(h, src=0)
            parts.append(full[2](h).detach())
        print(f"pipeline parallel: largest output difference   {(torch.cat(parts) - ref(x)).abs().max().item():.1e}")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(2, 29533), nprocs=2)
    print("\nPipeline efficiency M / (M + K - 1):")
    for K, M in ((4, 1), (4, 4), (4, 16), (4, 64)):
        print(f"  {K} stages, {M:2d} micro-batches: {M / (M + K - 1):.0%}")
    print("Training memory at 16 bytes per parameter:")
    for n in (1, 8, 70, 405):
        print(f"  {n:3d} B parameters: {n * 16 / 1000:.3f} TB, or {-(-n * 16 // 80)} GPUs of 80 GB before activations")
