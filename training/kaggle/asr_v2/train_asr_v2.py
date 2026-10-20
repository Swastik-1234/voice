"""Kaggle (T4) job, v2: Whisper large-v3-turbo LoRA on REAL human Hinglish speech + our B2B domain speech.

v1 trained only on synthetic TTS voices: 100% on its synthetic test, 84-88% quantity accuracy on a real voice
(template overfitting). v2 adds ~30 h of real human speech from agarwalayushi/hinglish (CC BY 4.0, 2,264 h total;
16 shards spread across the 816 so the mix covers different sources and speakers), keeps the domain clips
(oversampled x2 so quantities/products/cities aren't forgotten), and evaluates on a held-out real shard too.

(v1 description follows.)
Kaggle (T4) job: fine-tune Whisper large-v3-turbo (LoRA) for Hinglish B2B buyer speech.

Targets IndiaMART's #1 reported voice-bot failure - misheard quantities ("dhai hazaar" -> 3,000 / 20,000 /
5,000 in our own live calls) - plus similar-sounding product names and city names.

Train audio: synthesised HERE with open TTS (Kokoro Hindi voices, + MMS Hindi if available), then augmented
             (speed, noise, telephone band-limit). Labels: Deepgram-style mixed script with digits.
Test audio : Cartesia voices (different engine + unseen speakers), synthesised on the laptop, in the dataset.
Metrics    : WER/CER + entity accuracy (quantity value+unit, product, city) for base vs fine-tuned.

Dataset files: utterances_train.jsonl, test_audio/manifest.jsonl, test_audio/*.wav, entities.py
"""
import glob
import json
import os
import random
import subprocess
import sys
import time

subprocess.run("apt-get -qq update && apt-get -qq install -y espeak-ng > /dev/null", shell=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "jiwer", "soundfile", "librosa", "pyarrow"], check=True)
# The image's torchao is older than peft accepts; peft only needs it if present.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
# Kokoro pins python<3.13 but is pure Python; its English G2P needs spaCy (no py3.13 wheel). Install without
# the English extras and stub spaCy - only the Hindi (espeak) path is used.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--ignore-requires-python", "--no-deps",
                "kokoro==0.9.4", "misaki==0.9.4"])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "addict", "espeakng-loader", "phonemizer-fork", "num2words", "loguru"])
import types  # noqa: E402
sys.modules.setdefault("spacy", types.ModuleType("spacy"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import librosa  # noqa: E402
import jiwer  # noqa: E402

QUICK = os.environ.get("QUICK", "0") == "1"
OUT = "/kaggle/working"
SR = 16000
rng = random.Random(0)
np_rng = np.random.default_rng(0)
t0 = time.time()
data_dir = os.path.dirname(glob.glob("/kaggle/input/**/utterances_train.jsonl", recursive=True)[0])
sys.path.insert(0, data_dir)
from entities import extract_quantities, same_quantity  # noqa: E402  (same parser as the live agent)
ALIASES = json.load(open(f"{data_dir}/aliases.json"))


def has(hyp: str, name: str) -> bool:
    """Script-agnostic match: 'Indore' or 'इंदौर' both count (the downstream LLM understands either)."""
    return any(a.lower() in hyp.lower() for a in ALIASES.get(name.lower(), [name.lower()]))

train_rows = [json.loads(l) for l in open(f"{data_dir}/utterances_train.jsonl")][: 60 if QUICK else None]
test_rows = [json.loads(l) for l in open(f"{data_dir}/test_audio/manifest.jsonl")][: 20 if QUICK else None]
print("train utterances:", len(train_rows), "| test clips:", len(test_rows), "| gpu:", torch.cuda.get_device_name(0))

# ------------------------------------------------------------------ 1. synthesise training speech
KOKORO_VOICES = ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"]
try:
    from kokoro import KPipeline
    kokoro = KPipeline(lang_code="h")
    kokoro_tts_probe = [a for _, _, a in kokoro("नमस्ते", voice="hf_alpha")]
    print("kokoro OK")
except Exception as e:
    kokoro = None
    print("Kokoro unavailable, MMS-only:", repr(e)[:300])


def kokoro_tts(text: str, voice: str) -> np.ndarray:
    chunks = [a for _, _, a in kokoro(text, voice=voice)]
    audio = np.concatenate([c.numpy() if hasattr(c, "numpy") else c for c in chunks])
    return librosa.resample(audio.astype(np.float32), orig_sr=24000, target_sr=SR)


mms = None
try:
    from transformers import AutoTokenizer, VitsModel
    mms_tok = AutoTokenizer.from_pretrained("facebook/mms-tts-hin")
    mms = VitsModel.from_pretrained("facebook/mms-tts-hin").to("cuda").eval()
except Exception as e:
    print("MMS-TTS unavailable:", e)


@torch.no_grad()
def mms_tts(text: str) -> np.ndarray:
    ids = mms_tok(text, return_tensors="pt").to("cuda")
    wav = mms(**ids).waveform[0].float().cpu().numpy()
    return librosa.resample(wav, orig_sr=mms.config.sampling_rate, target_sr=SR)


def augment(x: np.ndarray) -> np.ndarray:
    """Pitch shift (speaker variety), speed perturbation, telephone channel (8 kHz band-limit), noise, gain."""
    if kokoro is None or rng.random() < 0.3:
        x = librosa.effects.pitch_shift(x, sr=SR, n_steps=rng.uniform(-4, 4))
    if rng.random() < 0.7:
        x = librosa.effects.time_stretch(x, rate=rng.uniform(0.88, 1.12))
    if rng.random() < 0.5:
        x = librosa.resample(librosa.resample(x, orig_sr=SR, target_sr=8000), orig_sr=8000, target_sr=SR)
    if rng.random() < 0.7:
        snr = rng.uniform(8, 30)
        p = np.mean(x ** 2) + 1e-9
        x = x + np_rng.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(x))
    x = x * rng.uniform(0.5, 1.2)
    return np.clip(x, -1, 1).astype(np.float32)


train_audio = []
for i, r in enumerate(train_rows):
    try:
        use_mms = mms is not None and (kokoro is None or rng.random() < 0.2)
        a = mms_tts(r["spoken"]) if use_mms else kokoro_tts(r["spoken"], KOKORO_VOICES[i % len(KOKORO_VOICES)])
        train_audio.append((augment(a), r["label"]))
    except Exception as e:
        print("tts failed:", r["id"], e)
    if i % 200 == 0:
        print(f"synth {i}/{len(train_rows)}  {time.time() - t0:.0f}s")
os.makedirs(f"{OUT}/samples", exist_ok=True)
for k, (a, lab) in enumerate(train_audio[:5]):            # a few samples to listen to
    sf.write(f"{OUT}/samples/train_{k}.wav", a, SR)
print("synthesised:", len(train_audio), f"in {time.time() - t0:.0f}s", "| kokoro:", kokoro is not None, "| mms:", mms is not None)
if not train_audio:
    raise SystemExit("no training audio could be synthesised")

# ------------------------------------------------------------------ 1b. real human speech (streamed shards)
import io  # noqa: E402
import re  # noqa: E402
import urllib.request  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HF = "https://huggingface.co/datasets/agarwalayushi/hinglish/resolve/main/data/train-{:05d}-of-00816.parquet"
TRAIN_SHARDS = [2] if QUICK else [0, 51, 102, 153, 204, 255, 306, 357, 459, 510, 561, 612, 663, 714, 765, 815]
TEST_SHARDS = [408, 400, 300, 600, 700, 100, 200, 500]   # never trained on: real-speaker generalisation
PER_SHARD = 60 if QUICK else 850


def real_clips(shard: int, limit: int) -> list[tuple[np.ndarray, str]]:
    path = f"/tmp/shard{shard}.parquet"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(HF.format(shard), path)
            break
        except Exception as e:
            print("download retry", shard, e)
            time.sleep(5)
    out, srcs, why = [], {}, {"empty": 0, "duration": 0, "tts_mos": 0, "decode": 0}
    tab = pq.read_table(path).to_pylist()
    rng.shuffle(tab)
    for r in tab:
        q = str(r.get("quality") or "")
        raw = r.get("text") or ""
        # Only <hi-en> rows: the <hi> rows are largely misaligned or translated text (v2 test: hypothesis matched
        # the reference in 18% of <hi> clips, so even the base model scored 90% WER), and their tag leaked into
        # training targets ("omiasthi", "->hi》" in v2 output). Strip any tag from what remains.
        if not raw.startswith("<hi-en>"):
            why["not_hi_en"] = why.get("not_hi_en", 0) + 1
            continue
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]{1,12}>", " ", raw)).strip()
        if not text or len(text) > 220:
            why["empty"] += 1
            continue
        if q and not q.replace(".0", "").isdigit():  # MOS-scored rows come from TTS corpora: not real people
            why["tts_mos"] += 1
            continue
        try:
            a, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if a.ndim > 1:
                a = a.mean(1)
        except Exception:
            why["decode"] += 1
            continue
        # duration from the audio itself: the `duration` field is only reliable in some source corpora (a full run
        # rejected 15 of 16 shards on it)
        dur = len(a) / sr
        if not (1.0 <= dur <= 12.0):
            why["duration"] += 1
            continue
        if sr != SR:
            a = librosa.resample(a, orig_sr=sr, target_sr=SR)
        out.append((a.astype(np.float32), text))
        srcs[q] = srcs.get(q, 0) + 1
        if len(out) >= limit:
            break
    os.remove(path)
    print(f"shard {shard}: {len(out)} clips, quality {srcs}, rejected {why}  {time.time() - t0:.0f}s", flush=True)
    return out


real_train = [c for s in TRAIN_SHARDS for c in real_clips(s, PER_SHARD)]
real_test = []
for s in TEST_SHARDS:                                # some shards are TTS corpora or long clips: keep looking
    real_test += real_clips(s, (40 if QUICK else 300) - len(real_test))
    if len(real_test) >= (40 if QUICK else 300):
        break
print("real speech:", len(real_train), "train clips,", round(sum(len(a) for a, _ in real_train) / SR / 3600, 1), "h |",
      len(real_test), "held-out test clips")
train_audio = real_train + train_audio * 2          # domain clips oversampled x2

# free the TTS models: the T4 has 15 GB and Whisper training needs all of it
import gc  # noqa: E402
kokoro = mms = None
gc.collect()
torch.cuda.empty_cache()

# ------------------------------------------------------------------ 2. Whisper + LoRA
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

BASE = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(BASE, language="hindi", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float16).to("cuda")
model.generation_config.language = "hindi"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None


def load_test():
    return [(librosa.load(f"{data_dir}/test_audio/{r['audio']}", sr=SR)[0], r) for r in test_rows]


test_audio = load_test()


@torch.no_grad()
def transcribe(m, audio_list, bs=8):
    m.eval()
    outs = []
    for i in range(0, len(audio_list), bs):
        feats = proc.feature_extractor([a for a in audio_list[i:i + bs]], sampling_rate=SR, return_tensors="pt")
        ids = m.generate(input_features=feats.input_features.to("cuda", torch.float16), max_new_tokens=120)
        outs += proc.batch_decode(ids, skip_special_tokens=True)
    return [o.strip() for o in outs]


def score(hyps, rows):
    refs = [r["label"] for r in rows]
    q_ok = p_ok = c_ok = q_n = p_n = c_n = 0
    for h, r in zip(hyps, rows):
        e = r["entities"]
        if e.get("quantity"):
            q_n += 1
            qs = [q for q in extract_quantities(h) if q["unit"]]
            q_ok += any(same_quantity(q, e["quantity"]) for q in qs)
        if e.get("product"):
            p_n += 1
            p_ok += has(h, e["product"])
        if e.get("city"):
            c_n += 1
            c_ok += has(h, e["city"])
    return {"wer": round(jiwer.wer(refs, hyps), 4), "cer": round(jiwer.cer(refs, hyps), 4),
            "quantity_acc": round(q_ok / max(1, q_n), 4), "product_acc": round(p_ok / max(1, p_n), 4),
            "city_acc": round(c_ok / max(1, c_n), 4), "n": len(rows)}


def score_real(hyps, refs):
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0900-\u097F]", " ", s.lower())).strip()
    return {"wer": round(jiwer.wer([norm(r) for r in refs], [norm(h) for h in hyps]), 4),
            "cer": round(jiwer.cer([norm(r) for r in refs], [norm(h) for h in hyps]), 4), "n": len(refs)}


base_hyps = transcribe(model, [a for a, _ in test_audio])
base_scores = score(base_hyps, [r for _, r in test_audio])
base_real = score_real(transcribe(model, [a for a, _ in real_test]), [t for _, t in real_test])
print("BASE:", base_scores, "| real held-out:", base_real)

model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                                         target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
model.print_trainable_parameters()
model.base_model.model.config.use_cache = False
model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.base_model.model.enable_input_require_grads()
for n, p in model.named_parameters():          # LoRA params in fp32 for stable fp16 mixed-precision training
    if p.requires_grad:
        p.data = p.data.float()

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
scaler = torch.cuda.amp.GradScaler()
EPOCHS, BS, ACC = 1, 4, 4                       # one pass over ~13k real + 4k domain clips; effective batch 16
steps_total = EPOCHS * (len(train_audio) // BS) // ACC
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=max(1, steps_total), pct_start=0.1)
prefix = proc.tokenizer.prefix_tokens          # <|startoftranscript|><|hi|><|transcribe|><|notimestamps|>
step = 0
for ep in range(EPOCHS):
    model.train()
    rng.shuffle(train_audio)
    for i in range(0, len(train_audio) - BS + 1, BS):
        batch = train_audio[i:i + BS]
        feats = proc.feature_extractor([a for a, _ in batch], sampling_rate=SR, return_tensors="pt").input_features
        lab = proc.tokenizer([t for _, t in batch], padding=True, return_tensors="pt")
        labels = lab.input_ids.masked_fill(lab.attention_mask == 0, -100)
        if (labels[:, 0] == prefix[0]).all():       # the model prepends the start token itself
            labels = labels[:, 1:]
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_features=feats.to("cuda", torch.float16), labels=labels.to("cuda")).loss / ACC
        scaler.scale(loss).backward()
        if (i // BS + 1) % ACC == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            if step < steps_total:
                sched.step()
            step += 1
            if step % 20 == 0:
                print(f"epoch {ep} step {step}/{steps_total} loss {loss.item() * ACC:.3f}  {time.time() - t0:.0f}s")

model.base_model.model.config.use_cache = True
ft_hyps = transcribe(model, [a for a, _ in test_audio])
ft_scores = score(ft_hyps, [r for _, r in test_audio])
ft_real_hyps = transcribe(model, [a for a, _ in real_test])
ft_real = score_real(ft_real_hyps, [t for _, t in real_test])
print("FINE-TUNED:", ft_scores, "| real held-out:", ft_real)
with open(f"{OUT}/real_test_predictions.jsonl", "w") as f:
    for (a, ref), h in zip(real_test, ft_real_hyps):
        f.write(json.dumps({"ref": ref, "hyp": h}, ensure_ascii=False) + "\n")

with open(f"{OUT}/asr_test_predictions.jsonl", "w") as f:
    for (a, r), b, ft in zip(test_audio, base_hyps, ft_hyps):
        f.write(json.dumps({"id": r["id"], "label": r["label"], "base": b, "finetuned": ft,
                            "entities": r["entities"]}, ensure_ascii=False) + "\n")
model.save_pretrained(f"{OUT}/whisper-hinglish-v2-lora")
if not QUICK:
    merged = model.merge_and_unload()
    merged.save_pretrained(f"{OUT}/whisper-hinglish-v2-merged")
    proc.save_pretrained(f"{OUT}/whisper-hinglish-v2-merged")
json.dump({"base_model": BASE, "train_clips": len(train_audio), "real_train_clips": len(real_train),
           "real_train_hours": round(sum(len(a) for a, _ in real_train) / SR / 3600, 2), "test_clips": len(test_audio),
           "base": base_scores, "finetuned": ft_scores, "base_real_heldout": base_real, "finetuned_real_heldout": ft_real,
           "minutes": round((time.time() - t0) / 60, 1)},
          open(f"{OUT}/metrics.json", "w"), indent=2)
print(open(f"{OUT}/metrics.json").read())
