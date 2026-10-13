"""Score STT systems on REAL human recordings (web/record.html -> data/asr/real/*.wav).

Systems: Deepgram (production config), base Whisper-turbo (MLX), our fine-tuned Whisper (transformers, merged LoRA).
Metric that matters: quantity value+unit recovered (IndiaMART's #1 failure), plus CER.
"""
import asyncio, json, sys, wave
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import httpx, jiwer
from app.agent.entities import extract_quantities, same_quantity
from app.agent.knowledge import keyterms
from app.config import settings

D = Path("data/asr/real")


def load(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


async def deepgram(rows):
    params = [("model", "nova-3"), ("language", "multi"), ("smart_format", "false"), ("numerals", "true"),
              ("punctuate", "true")] + [("keyterm", k) for k in keyterms()]
    async with httpx.AsyncClient(timeout=60) as cl:
        out = []
        for r in rows:
            resp = await cl.post("https://api.deepgram.com/v1/listen", params=params, content=(D / f"{r['id']}.wav").read_bytes(),
                                 headers={"Authorization": f"Token {settings.deepgram_api_key}", "Content-Type": "audio/wav"})
            out.append(resp.json()["results"]["channels"][0]["alternatives"][0]["transcript"])
        return out


def whisper_mlx(rows):
    import mlx_whisper
    return [mlx_whisper.transcribe(load(D / f"{r['id']}.wav"), path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                                   language="hi", condition_on_previous_text=False)["text"].strip() for r in rows]


def whisper_ft(rows, path="models/kaggle-asr/whisper-hinglish-merged"):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(path)
    model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float32).eval()
    out = []
    for r in rows:
        f = proc.feature_extractor(load(D / f"{r['id']}.wav"), sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(input_features=f, language="hindi", task="transcribe", max_new_tokens=120)
        out.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
    return out


def score(hyps, rows):
    q = sum(any(same_quantity(x, r["quantity"]) for x in extract_quantities(h) if x["unit"]) for h, r in zip(hyps, rows))
    return {"quantity_acc": round(q / len(rows), 3), "cer": round(jiwer.cer([r["text"] for r in rows], hyps), 3), "n": len(rows)}


if __name__ == "__main__":
    rows = [r for r in json.load(open(D / "sentences.json")) if (D / f"{r['id']}.wav").exists()]
    print("recordings:", len(rows))
    results, preds = {}, {}
    preds["deepgram"] = asyncio.run(deepgram(rows))
    preds["whisper_base"] = whisper_mlx(rows)
    if Path("models/kaggle-asr/whisper-hinglish-merged").exists():
        preds["whisper_finetuned"] = whisper_ft(rows)
    for k, h in preds.items():
        results[k] = score(h, rows)
        print(f"{k:18s}", results[k])
    (D / "results.json").write_text(json.dumps({"scores": results, "predictions": [
        {"id": r["id"], "ref": r["text"], **{k: preds[k][i] for k in preds}} for i, r in enumerate(rows)]}, ensure_ascii=False, indent=1))
