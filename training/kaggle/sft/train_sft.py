"""Kaggle (T4) job: QLoRA SFT of a small student on verified teacher turns.

Inputs  (/kaggle/input/<dataset>/): sft_train.jsonl, sft_val.jsonl, dpo_prompts.jsonl (optional)
Outputs (/kaggle/working/):
  gen_base_val.jsonl   student BEFORE training on held-out prompts     -> eval baseline
  gen_sft_val.jsonl    student AFTER  training on held-out prompts     -> eval
  dpo_candidates.jsonl K sampled replies per prompt from the SFT model -> scored locally into DPO pairs
  asha-sft-lora/       LoRA adapter
  asha-sft-gguf/       merged model, GGUF q4_k_m (for Ollama on a laptop)
  metrics.json
"""
import glob
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth"], check=True)

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

BASE = os.environ.get("BASE_MODEL", "unsloth/Qwen3-4B-Instruct-2507")
MAX_LEN = 4096
QUICK = os.environ.get("QUICK", "0") == "1"           # smoke-test mode: a few steps only
OUT = "/kaggle/working"
data_dir = os.path.dirname(glob.glob("/kaggle/input/**/sft_train.jsonl", recursive=True)[0])
print("data:", data_dir, "| base:", BASE, "| gpu:", torch.cuda.get_device_name(0))
t_start = time.time()

model, tok = FastLanguageModel.from_pretrained(BASE, max_seq_length=MAX_LEN, load_in_4bit=True, dtype=None)


def load_jsonl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


val_rows = load_jsonl(f"{data_dir}/sft_val.jsonl")


@torch.no_grad()
def generate(rows, path, n_samples=1, temperature=0.7, limit=None):
    FastLanguageModel.for_inference(model)
    with open(path, "w") as f:
        for r in rows[:limit]:
            prompt = r["messages"][:-1] if r["messages"][-1]["role"] == "assistant" else r["messages"]
            ids = tok.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt").to("cuda")
            outs = []
            for _ in range(n_samples):
                g = model.generate(input_ids=ids, max_new_tokens=90, do_sample=True, temperature=temperature, top_p=0.9)
                outs.append(tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip())
            f.write(json.dumps({"prompt": prompt, "reference": r["messages"][-1]["content"]
                                if r["messages"][-1]["role"] == "assistant" else None, "outputs": outs},
                               ensure_ascii=False) + "\n")


# 1) baseline generations (student before any training)
generate(val_rows, f"{OUT}/gen_base_val.jsonl", limit=8 if QUICK else None)

# 2) SFT
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], random_state=0)

def render(m):
    # Qwen3's shared chat template inserts an empty "<think>\n\n</think>\n\n" before the last assistant turn;
    # the Instruct-2507 model is served WITHOUT it, so strip it to keep training == inference format.
    return tok.apply_chat_template(m, tokenize=False).replace("<think>\n\n</think>\n\n", "")


fmt = lambda b: {"text": [render(m) for m in b["messages"]]}
train = load_dataset("json", data_files=f"{data_dir}/sft_train.jsonl")["train"].map(fmt, batched=True)
val = load_dataset("json", data_files=f"{data_dir}/sft_val.jsonl")["train"].map(fmt, batched=True)
print("train examples:", len(train), "val examples:", len(val))

trainer = SFTTrainer(
    model=model, tokenizer=tok, train_dataset=train, eval_dataset=val,
    args=SFTConfig(
        dataset_text_field="text", max_seq_length=MAX_LEN, per_device_train_batch_size=2,
        gradient_accumulation_steps=4, num_train_epochs=2 if len(train) < 3000 else 1, max_steps=10 if QUICK else -1,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=5,
        eval_strategy="epoch" if not QUICK else "no", save_strategy="no", fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(), optim="adamw_8bit", weight_decay=0.01, seed=0, output_dir=f"{OUT}/ckpt",
        report_to="none", packing=False, padding_free=False),   # padding-free mis-aligned the response mask (v1 bug)
)
# loss only on the agent's replies, never on the system prompt / caller text / hints
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

# Sanity check BEFORE spending GPU hours: the trained-on tokens must be exactly the agent's replies.
ex = trainer.train_dataset[0]
trained = tok.decode([i for i, l in zip(ex["input_ids"], ex["labels"]) if l != -100])
print("TRAINED-ON TOKENS (example 0):", repr(trained[:400]))
last_reply = train[0]["messages"][-1]["content"].strip()
assert last_reply[:30] in trained and "<|im_start|>user" not in trained and "tool_call" not in trained \
    and "<think>" not in trained, "response mask / template is wrong"
stats = trainer.train()
eval_loss = trainer.evaluate().get("eval_loss") if len(val) else None

# 3) after-training generations + DPO candidates
generate(val_rows, f"{OUT}/gen_sft_val.jsonl", limit=8 if QUICK else None)
dpo_rows = load_jsonl(f"{data_dir}/dpo_prompts.jsonl")
if dpo_rows:
    generate(dpo_rows, f"{OUT}/dpo_candidates.jsonl", n_samples=4, temperature=1.0, limit=10 if QUICK else 150)

# 4) save
model.save_pretrained(f"{OUT}/asha-sft-lora")
tok.save_pretrained(f"{OUT}/asha-sft-lora")
if not QUICK:
    # merged SFT weights = the REFERENCE model for the DPO stage
    model.save_pretrained_merged(f"{OUT}/asha-sft-merged", tok, save_method="merged_16bit")
    try:
        model.save_pretrained_gguf(f"{OUT}/asha-sft-gguf", tok, quantization_method="q4_k_m")
    except Exception as e:                              # GGUF export needs llama.cpp; never lose the run over it
        print("GGUF export failed:", e)

json.dump({"base": BASE, "train_examples": len(train), "val_examples": len(val),
           "train_loss": stats.training_loss, "eval_loss": eval_loss, "minutes": round((time.time() - t_start) / 60, 1)},
          open(f"{OUT}/metrics.json", "w"), indent=2)
print(open(f"{OUT}/metrics.json").read())
