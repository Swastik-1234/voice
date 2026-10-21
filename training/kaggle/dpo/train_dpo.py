"""Kaggle (T4) job: DPO on top of the SFT student.

Reference model = the SFT model (merged weights from the SFT job), NOT the original base: a fresh LoRA is
trained on top, and with the adapter disabled the network is exactly the SFT policy, which TRL uses as
the reference for the KL term.

Inputs : dataset with dpo_pairs.jsonl + sft_val.jsonl ; kernel output of the SFT job (asha-sft-merged/)
Outputs: gen_dpo_val.jsonl, asha-dpo-lora/, asha-dpo-gguf/ (q4_k_m), metrics.json
"""
import glob
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth"], check=True)

import torch  # noqa: E402
from unsloth import FastLanguageModel, PatchDPOTrainer  # noqa: E402

PatchDPOTrainer()
from datasets import Dataset  # noqa: E402
from trl import DPOConfig, DPOTrainer  # noqa: E402

QUICK = os.environ.get("QUICK", "0") == "1"
OUT = "/kaggle/working"
MAX_LEN = 4096
t0 = time.time()
pairs_path = glob.glob("/kaggle/input/**/dpo_pairs.jsonl", recursive=True)[0]
val_path = glob.glob("/kaggle/input/**/sft_val.jsonl", recursive=True)[0]
sft_dir = os.path.dirname(glob.glob("/kaggle/input/**/asha-sft-merged/config.json", recursive=True)[0])
print("pairs:", pairs_path, "| sft ref:", sft_dir, "| gpu:", torch.cuda.get_device_name(0))

model, tok = FastLanguageModel.from_pretrained(sft_dir, max_seq_length=MAX_LEN, load_in_4bit=True, dtype=None)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], random_state=0)

rows = [json.loads(l) for l in open(pairs_path)]
ds = Dataset.from_list([{
    "prompt": tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True),
    "chosen": r["chosen"] + tok.eos_token, "rejected": r["rejected"] + tok.eos_token} for r in rows])
split = ds.train_test_split(test_size=0.1, seed=0) if len(ds) > 20 else {"train": ds, "test": ds}
print("pairs:", len(ds))

trainer = DPOTrainer(
    model=model, ref_model=None, tokenizer=tok, train_dataset=split["train"], eval_dataset=split["test"],
    args=DPOConfig(
        # v1/v2 (79/171 pairs): lr 2e-5 x 4 epochs, no held-out eval -> v2 lost to SFT end to end (65% vs 70%).
        # v3: more pairs, fewer epochs, lower LR, held-out eval every 20 steps. TRL logs rewards/chosen,
        # rewards/rejected, rewards/margins and logps/chosen: if logps/chosen FALLS while margins rise, the model is
        # learning to push both down (a known DPO failure) -> stop. Accuracy alone can look great on broken models,
        # so the real check stays the end-to-end gym run.
        beta=float(os.getenv("DPO_BETA", "0.1")), learning_rate=float(os.getenv("DPO_LR", "1e-5")),
        num_train_epochs=float(os.getenv("DPO_EPOCHS", "2" if len(rows) < 1000 else "1")), max_steps=8 if QUICK else -1,
        per_device_train_batch_size=1, gradient_accumulation_steps=8, warmup_ratio=0.1, lr_scheduler_type="cosine",
        max_length=MAX_LEN, max_prompt_length=MAX_LEN - 256, logging_steps=5, eval_strategy="steps", eval_steps=20,
        save_strategy="no",
        fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(), optim="adamw_8bit",
        output_dir=f"{OUT}/ckpt", report_to="none", seed=0),
)
stats = trainer.train()
ev = trainer.evaluate()

FastLanguageModel.for_inference(model)
val = [json.loads(l) for l in open(val_path)][: 8 if QUICK else None]
with open(f"{OUT}/gen_dpo_val.jsonl", "w") as f:
    for r in val:
        prompt = r["messages"][:-1]
        ids = tok.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt").to("cuda")
        g = model.generate(input_ids=ids, max_new_tokens=120, do_sample=True, temperature=0.7, top_p=0.9)
        f.write(json.dumps({"prompt": prompt, "reference": r["messages"][-1]["content"],
                            "outputs": [tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()]},
                           ensure_ascii=False) + "\n")

model.save_pretrained(f"{OUT}/asha-dpo-lora")
if not QUICK:
    try:
        model.save_pretrained_gguf(f"{OUT}/asha-dpo-gguf", tok, quantization_method="q4_k_m")
    except Exception as e:
        print("GGUF export failed:", e)
json.dump({"pairs": len(ds), "train_loss": stats.training_loss,
           "eval_rewards_accuracy": ev.get("eval_rewards/accuracies"), "eval_rewards_margin": ev.get("eval_rewards/margins"),
           "minutes": round((time.time() - t0) / 60, 1)}, open(f"{OUT}/metrics.json", "w"), indent=2)
print(open(f"{OUT}/metrics.json").read())
