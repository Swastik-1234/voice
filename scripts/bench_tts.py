"""TTS bake-off on what matters for IndiaMART calls:
  1. latency  - time to first audio for a short reply
  2. number intelligibility - speak a sentence with a Hindi-worded quantity, transcribe it back with Deepgram
     (batch), and check the quantity survives. A voice that slurs "ढाई हज़ार" loses the lead.
Providers without credit / keys are reported as unavailable, not silently skipped.

    python scripts/bench_tts.py [cartesia sarvam local]
"""
import asyncio, io, json, sys, time, wave
import numpy as np
sys.path.insert(0, ".")
import httpx
from app.agent.entities import extract_quantities, same_quantity
from app.config import settings

SENTENCES = [("जी, तो ढाई हज़ार मीटर पीवीसी पाइप, सही?", (2500, "meter")), ("आपको पाँच सौ किलो चाहिए, ठीक है?", (500, "kg")),
             ("तो डेढ़ सौ पीस, इंदौर में डिलीवरी।", (150, "piece")), ("साढ़े तीन हज़ार लीटर, सही है?", (3500, "litre")),
             ("पचहत्तर पीस, अगले हफ्ते तक।", (75, "piece")), ("दो टन टीएमटी बार, ठीक है?", (2, "tonne")),
             ("बारह सौ मीटर वायर चाहिए, सही?", (1200, "meter")), ("पंद्रह हज़ार पीस, लुधियाना में।", (15000, "piece"))]
VOICE = "a81fccdc-5595-4dfc-ae76-4de6a515b8a2"


def make(name):
    if name == "cartesia":
        from app.providers.tts_cartesia import CartesiaTTS; return CartesiaTTS()
    if name == "sarvam":
        from app.providers.tts_sarvam import SarvamTTS; return SarvamTTS()
    from app.providers.tts_local import LocalTTS; return LocalTTS()


async def stt(pcm: bytes) -> str:
    x = np.frombuffer(pcm, np.int16).astype(np.float32)
    y = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / settings.tts_sample_rate)), np.arange(len(x)), x).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(y.tobytes())
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post("https://api.deepgram.com/v1/listen", content=buf.getvalue(),
                         params=[("model", "nova-3"), ("language", "multi"), ("numerals", "true")],
                         headers={"Authorization": f"Token {settings.deepgram_api_key}", "Content-Type": "audio/wav"})
    return r.json()["results"]["channels"][0]["alternatives"][0]["transcript"]


async def bench(name):
    tts = make(name); ttfbs, ok, err = [], 0, None
    for text, (v, u) in SENTENCES:
        try:
            s = await tts.new_stream(VOICE, "hi")
            t0 = time.perf_counter(); await s.push_text(text); await s.end_text()
            pcm, first = b"", None
            async for a in s.audio():
                first = first or time.perf_counter() - t0; pcm += a
            if not pcm:
                err = getattr(s, "error", None) or "no audio"; break
            ttfbs.append(first * 1000)
            heard = await stt(pcm)
            ok += any(same_quantity(q, {"value": v, "unit": u}) for q in extract_quantities(heard) if q["unit"])
        except Exception as e:
            err = str(e)[:120]; break
    if err:
        return {"provider": name, "status": f"unavailable: {err}"}
    ttfbs.sort()
    return {"provider": name, "ttfb_median_ms": round(ttfbs[len(ttfbs) // 2]), "numbers_understood": f"{ok}/{len(SENTENCES)}"}


async def main(names):
    rows = [await bench(n) for n in names]
    for r in rows: print(r)
    json.dump(rows, open("data/tts_bench.json", "w"), ensure_ascii=False, indent=1)

asyncio.run(main(sys.argv[1:] or ["cartesia", "sarvam", "local"]))
