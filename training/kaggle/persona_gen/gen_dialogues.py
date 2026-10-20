"""Kaggle (2x T4) job: generate practice-call dialogues with an open teacher model playing BOTH sides.

Input : specs.jsonl (prepared locally by training/persona/prep_gen.py with the app's own prompts and hint format)
Teacher: Qwen3-14B-AWQ on vLLM (thinking disabled). Persona turns use the exact student format the on-device model
         will be served with (system prompt + private hint folded into each trainee turn).
Output: dialogues.jsonl  {id, archetype, level, turns:[{role, content}], outcome, persona_raw:[...]}
Filtering (rules, outcome consistency) and SFT/DPO building happen locally, so they can change without regenerating.
"""
import glob, json, os, re, subprocess, sys, time

QUICK = os.environ.get("QUICK", "0") == "1"
# vLLM in an ISOLATED venv: installing it into the image replaced the image's PyTorch and broke imports; plain
# transformers was ~10 min per dialogue turn for 16 dialogues on T4s (82 min for 7 turns, then OOM). Re-exec this
# script inside a venv that has its own torch + vLLM.
if not os.environ.get("IN_VENV"):
    # Kaggle's Python has no ensurepip (python -m venv fails) and vLLM has no 3.13 wheels: uv brings its own 3.12.
    # 0.9.x still runs on T4 (sm75); newer releases dropped the V0 engine that Turing GPUs need.
    venv = "/tmp/vllm-venv"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run(["uv", "venv", venv, "--python", "3.12", "-q"], check=True)
    r = subprocess.run(["uv", "pip", "install", "--python", f"{venv}/bin/python", "-q", "vllm==0.9.2",
                        "transformers==4.53.2"],              # 4.54+ clashes with vLLM 0.9 ("aimv2" already used)
                       capture_output=True, text=True)
    print("venv vllm install rc", r.returncode, r.stderr[-1500:], flush=True)
    if r.returncode == 0:
        env = dict(os.environ, IN_VENV="1")
        os.execve(f"{venv}/bin/python", [f"{venv}/bin/python", os.path.abspath(sys.argv[0])], env)
    print("falling back to the image's python", flush=True)
import torch  # noqa: E402

BACKEND = None
if os.environ.get("IN_VENV"):
    try:
        from vllm import LLM, SamplingParams  # noqa: E402
        BACKEND = "vllm"
    except Exception as e:
        print("vllm import failed in venv:", repr(e)[:800], flush=True)

t0 = time.time()
spec_path = glob.glob("/kaggle/input/**/specs.jsonl", recursive=True)[0]
specs = [json.loads(l) for l in open(spec_path)][: 16 if QUICK else None]
print("specs:", len(specs), "| gpus:", torch.cuda.device_count(), flush=True)
if BACKEND == "vllm":
    llm = None
    for name, tp in (("Qwen/Qwen3-14B-AWQ", torch.cuda.device_count()), ("Qwen/Qwen3-8B-AWQ", 1)):
        try:
            llm = LLM(name, quantization="awq", dtype="half", tensor_parallel_size=tp, max_model_len=6144,
                      gpu_memory_utilization=0.90, enable_prefix_caching=False, seed=0)   # its Triton kernel fails to compile on T4 (sm75)
            TEACHER = f"{name.split('/')[-1]} (vLLM, tp={tp})"
            break
        except Exception as e:
            print(f"vLLM failed with {name} tp={tp}:", repr(e)[-1200:], flush=True)
    if llm is None:
        raise SystemExit("vLLM could not start on these GPUs")
    PERSONA = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=140)
    TRAINEE = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=140)
if BACKEND is None:
    pip = (["uv", "pip", "install", "--python", sys.executable] if os.environ.get("IN_VENV")
           else [sys.executable, "-m", "pip", "install"])          # the uv venv has no pip
    subprocess.run(pip + ["-q", "bitsandbytes", "accelerate"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
    MODEL = "unsloth/Qwen3-8B-bnb-4bit"
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    hf = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", torch_dtype=torch.float16)
    PERSONA, TRAINEE = {"temperature": 0.7, "top_p": 0.9}, {"temperature": 0.8, "top_p": 0.95}
    TEACHER = "Qwen3-8B-bnb-4bit (transformers)"
    BACKEND = "hf"
print("teacher:", TEACHER, flush=True)
TAG = re.compile(r"\[\[([A-Z_]+)\]\]")
THINK = re.compile(r"<think>.*?</think>", re.S)
HINT_PREFIX_TURN = "\n\n[CALLER]: "


def clean(s):
    return THINK.sub("", s).strip()


def chat(convs, sp):
    if BACKEND == "vllm":
        outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [clean(o.outputs[0].text) for o in outs]
    res = []
    for i in range(0, len(convs), 4):                       # small batches: the KV cache must fit a T4 (12 ran out)
        texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for c in convs[i:i + 4]]
        enc = tok(texts, return_tensors="pt", padding=True).to(hf.device)
        with torch.no_grad():
            out = hf.generate(**enc, max_new_tokens=140, do_sample=True, pad_token_id=tok.eos_token_id, **sp)
        res += [clean(tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True)) for o in out]
    return res


from difflib import SequenceMatcher  # noqa: E402

HINT_PREFIX = "[CALL STATE - private, never read aloud]"
WRAP = "\nWRAP UP: you need to leave soon. End naturally in this reply or the next one."   # the live app's own hint


def similar(a, b):
    return bool(a and b) and SequenceMatcher(None, a, b).ratio() > 0.85


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def regen_repeats(items, convs, outs, prev_of, sp_hot):
    """Resample (once, hotter) any output that nearly repeats the same speaker's previous line."""
    redo = [i for i, o in enumerate(outs) if similar(TAG.sub("", o).strip(), prev_of(items[i]))]
    if redo:
        for i, o in zip(redo, chat([convs[i] for i in redo], sp_hot)):
            outs[i] = o
    return outs, len(redo)


dialogs = [{"spec": s, "turns": [{"role": "assistant", "content": s["opening"]}], "persona_raw": [], "hints": [],
            "slots": dict(s.get("slots0") or {}), "done": False, "outcome": "ongoing"} for s in specs]
MAX_TRAINEE_TURNS = 10
TRACK = (SamplingParams(temperature=0.0, max_tokens=400) if BACKEND == "vllm" else {"temperature": 0.01})
HOT_P = (SamplingParams(temperature=1.0, top_p=0.95, max_tokens=140) if BACKEND == "vllm" else {"temperature": 1.0, "top_p": 0.95})
redone = {"trainee": 0, "persona": 0}
last = lambda d, role: next((t["content"] for t in reversed(d["turns"]) if t["role"] == role), "")
for step in range(MAX_TRAINEE_TURNS):
    active = [d for d in dialogs if not d["done"]]
    if not active:
        break
    # 1. trainee speaks (sees the supplier as "user")
    convs = [[{"role": "system", "content": d["spec"]["trainee_system"]}] +
             [{"role": "user" if t["role"] == "assistant" else "assistant", "content": t["content"]} for t in d["turns"]]
             for d in active]
    outs, n = regen_repeats(active, convs, chat(convs, TRAINEE), lambda d: last(d, "user"), HOT_P)
    redone["trainee"] += n
    for d, said in zip(active, outs):
        if not said or "[[BYE]]" in said:
            d["done"] = True
            continue
        d["turns"].append({"role": "user", "content": said})
    active = [d for d in active if not d["done"]]
    # 2. the live mood tracker updates interest / patience / what was uncovered
    tconvs = []
    for d in active:
        convo = "\n".join(f"{t['role'].upper()}: {t['content']}" for t in d["turns"][-8:])
        tconvs.append([{"role": "system", "content": d["spec"]["tracker_system"]},
                       {"role": "user", "content": f"Current JSON: {json.dumps(d['slots'], ensure_ascii=False)}\n\n"
                                                   f"Conversation:\n{convo}"}])
    for d, out in zip(active, chat(tconvs, TRACK) if tconvs else []):
        for k, v in (parse_json(out).get("slots") or {}).items():
            if k in d["slots"] and k != "outcome" and v not in (None, "", [], {}):
                d["slots"][k] = v
    # 3. persona replies, in the on-device student format: hint (current mood) folded into the latest trainee turn
    convs = []
    for d in active:
        hint = f"{HINT_PREFIX}\nCALL STATE (live, private): {json.dumps(d['slots'], ensure_ascii=False)}"
        if step >= MAX_TRAINEE_TURNS - 3:
            hint += WRAP
        d["hints"].append(hint)
        msgs = [{"role": "system", "content": d["spec"]["system"]}]
        for k, t in enumerate(d["turns"]):
            if t["role"] == "user" and k == len(d["turns"]) - 1:
                msgs.append({"role": "user", "content": hint + HINT_PREFIX_TURN + t["content"]})
            elif t["role"] == "user":
                msgs.append({"role": "user", "content": "[CALLER]: " + t["content"]})
            else:
                msgs.append(dict(t))
        convs.append(msgs)
    outs, n = regen_repeats(active, convs, chat(convs, PERSONA), lambda d: last(d, "assistant"), HOT_P)
    redone["persona"] += n
    for d, reply in zip(active, outs):
        d["persona_raw"].append(reply)
        tags = TAG.findall(reply)
        spoken = TAG.sub("", reply).strip()
        d["turns"].append({"role": "assistant", "content": spoken or reply})
        if tags and (tags[0] == "MEETING_BOOKED" or not spoken.endswith("?")):
            d["done"] = True
            d["outcome"] = {"MEETING_BOOKED": "meeting_booked", "FOLLOW_UP": "follow_up"}.get(tags[0], "hung_up")
    print(f"step {step}: {len([d for d in dialogs if not d['done']])} active, resampled {redone}  {time.time() - t0:.0f}s",
          flush=True)

with open("/kaggle/working/dialogues.jsonl", "w") as f:
    for d in dialogs:
        s = d["spec"]
        f.write(json.dumps({"id": s["id"], "teacher": TEACHER, "archetype": s["archetype"], "level": s["level"], "turns": d["turns"],
                            "outcome": d["outcome"], "persona_raw": d["persona_raw"],
                            "hints": d["hints"], "final_slots": d["slots"]}, ensure_ascii=False) + "\n")
from collections import Counter  # noqa: E402
print("outcomes by level:", {lv: Counter(d["outcome"] for d in dialogs if d["spec"]["level"] == lv) for lv in ("expert", "strong", "weak")})
print(f"done in {(time.time() - t0) / 60:.1f} min")
