"""Section 11.6: does the bandwidth rule hold on a real machine? Builds a 0.6-billion-parameter model with random weights (its answers are
nonsense, its speed is not), measures memory bandwidth, and compares prediction with measurement. Needs llama.cpp and 4 GB of free disk.
    python sec_11_6_measure_ceiling.py /path/to/llama.cpp /path/to/llama.cpp/build/bin     # about 5 minutes"""
import json, os, pathlib, shutil, subprocess, sys, time
import numpy as np, torch
from transformers import LlamaConfig, LlamaForCausalLM
if len(sys.argv) < 3: raise SystemExit(__doc__)
SRC, BIN, D = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path("random600m"); THREADS = os.cpu_count()
def run(*a): r = subprocess.run([str(x) for x in a], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-800:]; return r.stdout
if not D.exists():
    torch.manual_seed(0); m = LlamaForCausalLM(LlamaConfig(vocab_size=4000, hidden_size=2048, intermediate_size=5632, num_hidden_layers=13, num_attention_heads=16, num_key_value_heads=4, max_position_embeddings=1024)).half()
    print(f"{m.num_parameters() / 1e6:.0f} million parameters"); m.save_pretrained(D); [shutil.copy(f"booklm/{f}", D) for f in ("tokenizer.model", "tokenizer_config.json", "tokenizer.json")]
run(sys.executable, SRC / "convert_hf_to_gguf.py", D, "--outfile", "r-f16.gguf", "--outtype", "f16")
a = np.ones(2 * 10**8, dtype=np.float32)                                    # 800 MB: far larger than any cache
from concurrent.futures import ThreadPoolExecutor
def read(part): return part.sum()
parts = np.array_split(a, THREADS); best = 0
with ThreadPoolExecutor(THREADS) as ex:
    for _ in range(8): t = time.perf_counter(); list(ex.map(read, parts)); best = max(best, a.nbytes / (time.perf_counter() - t) / 1e9)
print(f"memory bandwidth, reading with {THREADS} threads: {best:.1f} GB/s"); out = {"bandwidth": best, "rows": []}
for kind in ("f16", "Q8_0", "Q4_K_M"):
    f = f"r-{kind}.gguf"
    if kind != "f16": run(BIN / "llama-quantize", "r-f16.gguf", f, kind)
    gb = os.path.getsize(f) / 1e9; j = json.loads(run(BIN / "llama-bench", "-m", f, "-p", 128, "-n", 48, "-t", THREADS, "-r", 3, "-o", "json"))
    gen = next(x["avg_ts"] for x in j if x["n_gen"]); pre = next(x["avg_ts"] for x in j if x["n_prompt"] and not x["n_gen"])
    print(f"{kind:8s} {gb:5.2f} GB   ceiling {best / gb:5.1f}   measured {gen:5.1f} tokens/s ({gen * gb / best:.0%} of the ceiling)   reading a prompt {pre:6.1f} tokens/s"); out["rows"].append((kind, gb, best / gb, gen, pre))
json.dump(out, open("ceiling.json", "w"))
