"""Section 11.1: the Hugging Face libraries working together. Trains a tokeniser and a small Llama-type model on old
novels, saves them in the Hub's format and loads them again. No download from the Hub and no GPU.
    pip install transformers datasets accelerate sentencepiece torch
    copy gutenberg.txt from chapter-03 (run its download_data.py)
    python sec_11_1_own_model.py          # about 7 minutes on a 2-core CPU; writes the folder booklm/
"""
import os, pathlib, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sentencepiece as spm, torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, LlamaConfig,
                          LlamaForCausalLM, LlamaTokenizer, Trainer, TrainingArguments, pipeline, set_seed)
OUT, CTX = pathlib.Path("booklm"), 128

def train():
    set_seed(0); OUT.mkdir(exist_ok=True)
    # 1. a tokeniser of 4,000 pieces (Section 6.1)
    spm.SentencePieceTrainer.train(input="gutenberg.txt", model_prefix=str(OUT / "tokenizer"), vocab_size=4000, model_type="bpe",
                                   byte_fallback=True, unk_id=0, bos_id=1, eos_id=2, pad_id=-1, minloglevel=2, max_sentence_length=100000)
    tok = LlamaTokenizer.from_pretrained(str(OUT)); tok.pad_token = tok.eos_token
    # 2. Datasets: load, tokenise and cut into blocks; results are cached on disk
    data = load_dataset("text", data_files="gutenberg.txt", split="train").filter(lambda r: r["text"].strip() != "")
    data = data.map(lambda b: tok(b["text"]), batched=True, remove_columns=["text"])
    def blocks(b):
        ids = sum(b["input_ids"], []); n = len(ids) // CTX * CTX; return {"input_ids": [ids[i:i + CTX] for i in range(0, n, CTX)]}
    data = data.map(blocks, batched=True, remove_columns=data.column_names).train_test_split(0.02, shuffle=False); print(data)      # the last 2 per cent is held out
    (OUT / "heldout.txt").write_text(tok.decode(sum(data["test"]["input_ids"][:120], []), skip_special_tokens=True))
    # 3. Transformers: a configuration, a model with random weights, and the Trainer
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=256, intermediate_size=688, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=2048, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2)
    model = LlamaForCausalLM(cfg); print(f"{model.num_parameters():,} parameters")
    args = TrainingArguments(output_dir="booklm_runs", max_steps=int(os.getenv("STEPS", 1500)), per_device_train_batch_size=16, per_device_eval_batch_size=64, learning_rate=1e-3, warmup_steps=100,
                             lr_scheduler_type="cosine", weight_decay=0.1, logging_steps=250, eval_strategy="steps", eval_steps=500, save_strategy="no", report_to="none", use_cpu=True)
    Trainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["test"], data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()
    model.save_pretrained(OUT); tok.save_pretrained(OUT)

if __name__ == "__main__":
    if not (OUT / "config.json").exists(): train()
    for f in sorted(OUT.iterdir()): print(f"  {f.name:28s} {f.stat().st_size / 1e6:8.2f} MB")
    write = pipeline("text-generation", model=str(OUT)); set_seed(1)
    print(write("The captain looked at the sea and", max_new_tokens=40, do_sample=True, temperature=0.7)[0]["generated_text"])
