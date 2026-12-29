"""Lab 8.1 Part B (Section 8.10): QLoRA fine-tuning of an open-weight model.

Needs a GPU with at least 16 GB of memory (a free cloud-notebook T4 works for 1 to 3 billion
parameter models; use 24 GB for 7 to 8 billion). Install:
    pip install transformers peft trl datasets bitsandbytes accelerate
Set MODEL_ID to an instruction-tuned model whose licence permits fine-tuning for your purpose.
Data: chat-format JSONL as in Section 8.4 (python make_sample_data.py writes a small sample).

Tested with transformers 5.27, trl 1.20, peft 0.22, bitsandbytes 0.51 and datasets 5.2 (on a CPU with a tiny model).
Library interfaces in this area change quickly; check the TRL documentation for your version.
"""
import json, sys, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = sys.argv[1] if len(sys.argv) > 1 else "your-org/your-chosen-instruct-model"   # the model you have chosen
if "your-org" in MODEL_ID:
    sys.exit("Usage: python lab_8_1_part_b_qlora.py MODEL_ID   (see the docstring)")

GPU = torch.cuda.is_available()
BF16 = GPU and torch.cuda.is_bf16_supported(including_emulation=False)   # False on the free T4, which uses fp16
if not GPU: print("No GPU found: this will be extremely slow. Use it only to check the plumbing with a tiny model.")

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if BF16 or not GPU else torch.float16)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

data = load_dataset("json", data_files={"train": "data/train.jsonl", "test": "data/valid.jsonl"})

# Learn the replies, not the questions. assistant_only_loss needs a chat template with
# {% generation %} markers; if yours has none, use the prompt-completion format instead.
template = tokenizer.chat_template or ""
USE_ASSISTANT_ONLY = "{% generation %}" in template
if not USE_ASSISTANT_ONLY:
    def to_prompt_completion(row):
        return {"prompt": row["messages"][:-1], "completion": row["messages"][-1:]}
    data = data.map(to_prompt_completion, remove_columns=["messages"])
    print("Chat template has no generation markers: using prompt-completion format with completion-only loss.")

print("One formatted example:\n", tokenizer.apply_chat_template(
    load_dataset("json", data_files="data/train.jsonl")["train"][0]["messages"], tokenize=False)[:800])

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")

args = SFTConfig(output_dir="adapter-out", num_train_epochs=2, learning_rate=2e-4,
                 per_device_train_batch_size=4, gradient_accumulation_steps=4,
                 gradient_checkpointing=True, logging_steps=10, eval_strategy="epoch",
                 bf16=BF16, fp16=GPU and not BF16, use_cpu=not GPU,     # match the number format to the hardware
                 **({"assistant_only_loss": True} if USE_ASSISTANT_ONLY else {"completion_only_loss": True}))

trainer = SFTTrainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["test"],
                     peft_config=lora, processing_class=tokenizer)
trainer.train()
trainer.save_model("adapter-out")                     # saves only the small LoRA adapter
print("Adapter saved to adapter-out/. Next: python lab_8_1_part_b_try_and_merge.py", MODEL_ID)
