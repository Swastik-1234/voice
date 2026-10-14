"""Kaggle (T4) job: sample K replies per prompt from the SFT student, for rule-based DPO pairs.
Inputs : dataset with dpo_prompts.jsonl (prompt messages + teacher reply), kernel output of asha-sft (merged model)
Output : dpo_candidates_v2.jsonl  {prompt, reference, outputs[K]}
"""
import glob, json, os, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth"], check=True)
import torch  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402

QUICK = os.environ.get("QUICK", "0") == "1"
K, TEMP = 6, 1.1                       # higher temperature surfaces the student's typical failure modes
t0 = time.time()
sft_dir = os.path.dirname(glob.glob("/kaggle/input/**/asha-sft-merged/config.json", recursive=True)[0])
rows = [json.loads(l) for l in open(glob.glob("/kaggle/input/**/dpo_prompts.jsonl", recursive=True)[0])]
rows = rows[:12] if QUICK else rows
model, tok = FastLanguageModel.from_pretrained(sft_dir, max_seq_length=4096, load_in_4bit=True)
FastLanguageModel.for_inference(model)
with open("/kaggle/working/dpo_candidates_v2.jsonl", "w") as f:
    for i, r in enumerate(rows):
        prompt = r["messages"][:-1]
        ids = tok.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=90, do_sample=True, temperature=TEMP, top_p=0.95,
                               num_return_sequences=K)
        outs = [tok.decode(x[ids.shape[1]:], skip_special_tokens=True).strip() for x in g]
        f.write(json.dumps({"prompt": prompt, "reference": r["messages"][-1]["content"], "outputs": outs}, ensure_ascii=False) + "\n")
        if i % 25 == 0:
            print(f"{i}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
print("done", len(rows), "prompts in", round((time.time() - t0) / 60, 1), "min")
