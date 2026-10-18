"""Simulated phone-line ASR test: clean 16 kHz vs 8 kHz G.711 mu-law with 1% packet loss.

Real phone audio is narrowband (300-3400 Hz), companded by the codec, and loses packets. SquadStack's edge (Arth V2)
is ASR trained on real 8 kHz calls, so before any telephony we need to know how much ours drops. This simulates the
line on REAL human recordings (not TTS): the trainee's own 25 lines with known quantities (data/asr/real) and,
if given, real code-switched clips from agarwalayushi/hinglish.
It is a proxy: real lines add echo, AGC and operator noise. Re-run on real phone recordings when available.
usage: python training/asr/eval_phone.py [--hinglish-shard /path/shard.parquet --n 60]
"""
import argparse, asyncio, io, json, re, sys, wave
from pathlib import Path

import httpx, jiwer
import numpy as np

sys.path.insert(0, ".")
from app.agent.entities import extract_quantities, same_quantity  # noqa: E402
from app.agent.knowledge import keyterms  # noqa: E402
from app.config import settings  # noqa: E402

D = Path("data/asr/real")
SR = 16000
MU = 255.0


def to_phone(x: np.ndarray, rng: np.random.Generator, loss: float = 0.01) -> np.ndarray:
    """16 kHz float -> 8 kHz band-limited, G.711 mu-law encode/decode, random 20 ms packet loss -> 8 kHz float."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X[(f < 300) | (f > 3400)] = 0                       # telephone band
    y = np.fft.irfft(X, len(x))[::2]                    # decimate to 8 kHz (already band-limited)
    y = np.clip(y, -1, 1)
    enc = np.sign(y) * np.log1p(MU * np.abs(y)) / np.log1p(MU)          # mu-law compand
    q = np.round((enc + 1) / 2 * 255) / 255 * 2 - 1                      # 8-bit codewords
    y = np.sign(q) * (np.expm1(np.abs(q) * np.log1p(MU)) / MU)
    frame = 160                                                          # 20 ms at 8 kHz
    for i in range(0, len(y), frame):
        if rng.random() < loss:
            y[i:i + frame] = 0
    return y.astype(np.float32)


def wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def load16(p) -> np.ndarray:
    with wave.open(str(p)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        sr = w.getframerate()
    if sr != SR:
        x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / sr)), np.arange(len(x)), x).astype(np.float32)
    return x


async def deepgram(clips: list[tuple[bytes, str]]) -> list[str]:
    params = [("model", "nova-3"), ("language", settings.deepgram_language), ("numerals", "true"),
              ("smart_format", "false"), ("punctuate", "true")] + [("keyterm", k) for k in keyterms()[:30]]
    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(timeout=60) as c:
        async def one(b):
            async with sem:
                r = await c.post("https://api.deepgram.com/v1/listen", params=params, content=b,
                                 headers={"Authorization": f"Token {settings.deepgram_api_key}", "Content-Type": "audio/wav"})
                return r.json()["results"]["channels"][0]["alternatives"][0]["transcript"]
        return await asyncio.gather(*[one(b) for b, _ in clips])


def whisper(audio: list[np.ndarray], sr: int) -> list[str]:
    import mlx_whisper
    out = []
    for a in audio:
        if sr != SR:                                     # Whisper wants 16 kHz: upsample the phone audio back
            a = np.interp(np.linspace(0, len(a) - 1, len(a) * SR // sr), np.arange(len(a)), a).astype(np.float32)
        out.append(mlx_whisper.transcribe(a, path_or_hf_repo=settings.whisper_local_model, language="hi",
                                          condition_on_previous_text=False, temperature=0.0)["text"].strip())
    return out


norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\sऀ-ॿ]", " ", s.lower())).strip()


def main(a):
    rng = np.random.default_rng(0)
    rows = [r for r in json.load(open(D / "sentences.json")) if (D / f"{r['id']}.wav").exists()]
    clean = [load16(D / f"{r['id']}.wav") for r in rows]
    phone = [to_phone(x, rng) for x in clean]
    res = {}

    def qacc(hyps):
        return round(sum(any(same_quantity(x, r["quantity"]) for x in extract_quantities(h) if x["unit"])
                         for h, r in zip(hyps, rows)) / len(rows), 3)

    def cer(hyps, refs):
        return round(jiwer.cer([norm(r) for r in refs], [norm(h) for h in hyps]), 3)

    refs = [r["text"] for r in rows]
    for name, audio, sr in (("clean_16k", clean, SR), ("phone_8k_mulaw", phone, 8000)):
        dg = asyncio.run(deepgram([(wav_bytes(x, sr), "") for x in audio]))
        wh = whisper(audio, sr)
        res[f"your_voice/{name}"] = {"deepgram_qty": qacc(dg), "deepgram_cer": cer(dg, refs),
                                     "whisper_ft_qty": qacc(wh), "whisper_ft_cer": cer(wh, refs), "n": len(rows)}
        print(f"your voice  {name:15}", res[f"your_voice/{name}"], flush=True)
    if a.hinglish_shard:
        import pyarrow.parquet as pq
        import soundfile as sf
        t = [r for r in pq.read_table(a.hinglish_shard).to_pylist() if r["text"].startswith("<hi-en>")][: a.n]
        hc, href = [], []
        for r in t:
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if sr != SR:
                x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / sr)), np.arange(len(x)), x).astype(np.float32)
            hc.append(x)
            href.append(r["text"].replace("<hi-en>", ""))
        hp = [to_phone(x, rng) for x in hc]
        for name, audio, sr in (("clean_16k", hc, SR), ("phone_8k_mulaw", hp, 8000)):
            dg = asyncio.run(deepgram([(wav_bytes(x, sr), "") for x in audio]))
            res[f"real_hinglish/{name}"] = {"deepgram_cer": cer(dg, href), "n": len(audio)}
            print(f"real hinglish {name:15}", res[f"real_hinglish/{name}"], flush=True)
    Path("data/asr/phone_eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hinglish-shard")
    ap.add_argument("--n", type=int, default=60)
    main(ap.parse_args())
