"""Section 11.4: from a Hugging Face folder to a local server. Converts booklm/ to GGUF, makes 8-bit and 4-bit copies, compares them,
starts llama-server and calls it with the ordinary OpenAI client.
    1. python sec_11_1_own_model.py
    2. install llama.cpp (github.com/ggml-org/llama.cpp); this script needs its programs and its file convert_hf_to_gguf.py
    3. python sec_11_4_local_server.py /path/to/llama.cpp /path/to/llama.cpp/build/bin
It works the same way for any model folder that llama.cpp supports; change MODEL."""
import json, os, pathlib, re, subprocess, sys, time, urllib.request
if len(sys.argv) < 3: raise SystemExit(__doc__)
SRC, BIN, MODEL = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), "booklm"
def run(*a): r = subprocess.run([str(x) for x in a], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-800:]; return r.stdout + r.stderr
f16 = f"{MODEL}-f16.gguf"; run(sys.executable, SRC / "convert_hf_to_gguf.py", MODEL, "--outfile", f16, "--outtype", "f16"); rows = []
for kind in ("f16", "Q8_0", "Q4_K_M"):
    name = f"{MODEL}-{kind}.gguf"
    if kind != "f16": run(BIN / "llama-quantize", f16, name, kind)
    ppl = float(re.search(r"Final estimate: PPL = ([\d.]+)", run(BIN / "llama-perplexity", "-m", name, "-f", f"{MODEL}/heldout.txt", "-c", 128)).group(1))
    rows.append((kind, os.path.getsize(name) / 1e6, ppl)); print(f"{kind:8s} {rows[-1][1]:6.1f} MB   perplexity on unseen text {ppl:.2f}")
json.dump(rows, open("local_quant.json", "w"))
server = subprocess.Popen([str(BIN / "llama-server"), "-m", f"{MODEL}-Q8_0.gguf", "--port", "8080", "-c", "512"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try: urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=1); break
        except OSError: time.sleep(0.2)
    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
    r = client.completions.create(model=MODEL, prompt="The captain looked at the sea and", max_tokens=30, temperature=0.7, seed=1)
    print("answer through the OpenAI client:", r.choices[0].text.strip()); print("tokens:", r.usage.prompt_tokens, "in,", r.usage.completion_tokens, "out")
finally: server.terminate(); server.wait()
