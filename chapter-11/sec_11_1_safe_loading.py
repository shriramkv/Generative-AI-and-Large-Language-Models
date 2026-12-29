"""Section 11.1: why safetensors replaced pickle. Loading a pickle file can run code; loading safetensors cannot. Seconds."""
import os, pickle, torch
from safetensors.torch import load_file, save_file

class Surprise:                                              # what a hostile "checkpoint" could contain
    def __reduce__(self): return (print, ("   >>> this line was printed by the FILE, not by your program",))
with open("weights.pkl", "wb") as f: pickle.dump({"layer.weight": Surprise()}, f)
print("1. pickle.load:"); pickle.load(open("weights.pkl", "rb"))
print("2. torch.load with its safe default:")
try: torch.load("weights.pkl")
except Exception as e: print("   refused:", type(e).__name__)
save_file({"layer.weight": torch.ones(2, 3)}, "weights.safetensors"); print("3. safetensors:", load_file("weights.safetensors")["layer.weight"].shape, "tensors only")
print("   the file begins with a readable header:", open("weights.safetensors", "rb").read()[8:72])
for f in ("weights.pkl", "weights.safetensors"): os.remove(f)
