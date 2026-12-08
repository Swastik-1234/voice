"""Post-call audit: an independent second model re-checks what the live agent captured.

IndiaMART's production bot does this: a separate model re-transcribes each call, re-extracts specs and
quantities, and fixes discrepancies before the lead reaches sellers. Here:
  live STT  = Deepgram (cloud) or base pipeline, used in real time
  audit STT = our Hinglish fine-tuned Whisper (MLX, on-device), run on the caller's channel of the recording
For every caller turn both transcripts are parsed with the same deterministic quantity parser; the lead's
final quantity must be supported by what the auditor heard, otherwise the lead is flagged for review.
"""
from __future__ import annotations

import asyncio
import logging
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.agent.entities import collapse_repeats, extract_quantities, same_quantity
from app.config import settings

log = logging.getLogger("audit")
SR = 16000
_EXEC = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audit-mlx")   # MLX streams are per-thread
PAD = 0.3   # seconds of context around each caller turn


def _caller_channel(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())
    return x[:, 0].astype(np.float32) / 32768.0


def _transcribe_words(audio: np.ndarray) -> list[dict]:
    """Whole caller channel in ONE pass (Whisper hallucinates on short isolated clips; context helps),
    with word timestamps so words can be mapped back to the live agent's turns."""
    import mlx_whisper
    res = mlx_whisper.transcribe(audio, path_or_hf_repo=settings.whisper_local_model, language="hi",
                                 word_timestamps=True, condition_on_previous_text=False,
                                 no_speech_threshold=0.6, hallucination_silence_threshold=1.0)
    return [{"w": w["word"].strip(), "start": w["start"], "end": w["end"]}
            for s in res.get("segments", []) for w in s.get("words", [])]


def _audit_params(record: dict | None = None) -> list[tuple[str, str]]:
    """The live stream's settings (stt_deepgram.py): the same language, numerals without smart_format, and the same
    safe keyterms. language=multi returned Hindi in TELUGU script ("ఇప్పుడు తీసుకువ్వు థర్టీ", calls 164447, 165551,
    163749) and empty text on phone calls, flagging good calls for review."""
    from app.agent.knowledge import keyterms
    ctx = (record or {}).get("context") or {}
    names = [v for v in (ctx.get("city"), (ctx.get("buyer_name") or "").replace(" ji", ""),
                         (ctx.get("seller_name") or "").replace(" ji", ""), ctx.get("name")) if v]
    params = [("model", settings.deepgram_model), ("language", settings.deepgram_language), ("punctuate", "true"),
              ("smart_format", "false"), ("numerals", "true")]
    for t in keyterms(names, product=ctx.get("product") or ctx.get("searched"))[:50]:
        params.append(("keyterm", t))
    return params


async def _deepgram_batch_words(audio: np.ndarray, record: dict | None = None) -> list[dict]:
    """Cloud auditor: Deepgram in BATCH mode on the whole caller channel. Unlike the live stream it sees the full
    context at once. (Same vendor as the live STT, so less independent than a second model; the on-device
    path uses our fine-tuned Whisper instead.)"""
    import io

    import httpx
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    params = _audit_params(record)
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post("https://api.deepgram.com/v1/listen", params=params, content=buf.getvalue(),
                         headers={"Authorization": f"Token {settings.deepgram_api_key}", "Content-Type": "audio/wav"})
    alt = r.json()["results"]["channels"][0]["alternatives"][0]
    return [{"w": w.get("punctuated_word", w["word"]), "start": w["start"], "end": w["end"]} for w in alt.get("words", [])]


def _quantities(text: str) -> list[dict]:
    return [{"value": q["value"], "unit": q["unit"]} for q in extract_quantities(text) if q["unit"]]


def _numbers(text: str) -> list[float]:
    """Every number heard, with or without a unit ("सौ machine" -> 100)."""
    return [q["value"] for q in extract_quantities(text)]


async def run(record: dict, wav_path: Path) -> dict:
    loop = asyncio.get_running_loop()
    audio = await loop.run_in_executor(_EXEC, _caller_channel, wav_path)
    if settings.stt_provider == "deepgram":
        auditor = "deepgram-batch"
        words = await _deepgram_batch_words(audio, record)
    else:
        auditor = Path(settings.whisper_local_model).name
        words = await loop.run_in_executor(_EXEC, _transcribe_words, audio)
    turns, flags = [], []
    for t in record["transcript"]:
        if t["role"] != "user":
            continue
        audit_text = " ".join(w["w"] for w in words if t["t_start"] - PAD <= w["start"] <= t["t_end"] + PAD)
        live_q, audit_q = _quantities(t["text"]), _quantities(audit_text)
        agree = None
        if live_q and audit_q:
            agree = any(same_quantity(x, y) for x in live_q for y in audit_q)
        elif live_q or audit_q:             # one side has a unit-quantity: compare the bare numbers
            agree = bool(set(_numbers(t["text"])) & set(_numbers(audit_text)))
        if agree is False:
            flags.append({"t": round(t["t_start"], 1), "kind": "quantity_mismatch", "live": t["text"], "audit": audit_text})
        turns.append({"t": round(t["t_start"], 1), "live": t["text"], "audit": audit_text,
                      "live_quantities": live_q, "audit_quantities": audit_q, "agree": agree})

    lead_q = record.get("slots", {}).get("quantity")
    full_audit = collapse_repeats(" ".join(w["w"] for w in words))
    lead_supported = None
    if isinstance(lead_q, dict) and lead_q.get("value") is not None:
        lead_supported = any(same_quantity(lead_q, q) for q in _quantities(full_audit)) or \
            float(lead_q["value"]) in _numbers(full_audit)          # "सौ machine" supports 100 pieces
        if not lead_supported:
            flags.append({"kind": "lead_quantity_unverified", "lead": lead_q, "audit_heard": _numbers(full_audit)})
    verdict = "needs_review" if any(f["kind"] == "lead_quantity_unverified" for f in flags) else (
        "verified" if lead_supported else "no_quantity_to_verify")
    return {"auditor": auditor, "verdict": verdict, "lead_quantity": lead_q,
            "lead_supported_by_audit": lead_supported, "flags": flags, "turns": turns, "audit_transcript": full_audit}
