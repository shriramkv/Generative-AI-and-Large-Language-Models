"""Lab 8.1 Part B (Section 8.10): compare answers with and without the adapter, then merge it into the model.
Usage: python lab_8_1_part_b_try_and_merge.py MODEL_ID        (after lab_8_1_part_b_qlora.py has written adapter-out/)"""
import json, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_ID = sys.argv[1]
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
tok = AutoTokenizer.from_pretrained(MODEL_ID)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)          # full precision, not 4-bit
model = PeftModel.from_pretrained(base, "adapter-out").eval()

def reply(messages, max_new_tokens=200):
    x = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
    y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()

for line in open("data/valid.jsonl", encoding="utf-8"):
    messages = json.loads(line)["messages"]
    print("\nUSER    :", messages[1]["content"])
    with model.disable_adapter():
        print("BEFORE  :", reply(messages[:-1]))
    print("AFTER   :", reply(messages[:-1]))
    print("EXPECTED:", messages[-1]["content"])

merged = model.merge_and_unload()                                    # W + (alpha / r) B A, once and for all
merged.save_pretrained("merged-model"); tok.save_pretrained("merged-model")
mb = lambda d: sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".safetensors")) / 1e6
print(f"\nadapter on disk {mb('adapter-out'):.1f} MB, merged model {mb('merged-model'):.1f} MB")
