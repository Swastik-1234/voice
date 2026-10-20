"""Where does Bulbul's first-audio time go? Connect + config vs synthesis, by text length, cold vs pre-opened socket.
usage: python scripts/bench_tts_latency.py   (a few short syntheses: negligible credit)"""
import asyncio, base64, json, sys, time
sys.path.insert(0, ".")
from websockets.asyncio.client import connect  # noqa: E402
from app.config import settings  # noqa: E402
from app.providers.tts_sarvam import URL  # noqa: E402

TEXTS = {"clause (9)": "हाँ बोलो,", "sentence (38)": "फिर से इंडियामार्ट? कितनी बार कॉल करोगे?",
         "two sentences (95)": "देखिए, पिछली बार भी यही बोला था। छोटे छोटे ऑर्डर आए, और बाहर के खरीदार कभी जवाब नहीं देते थे।"}


async def open_ws():
    t = time.monotonic()
    ws = await connect(URL.format(model=settings.sarvam_tts_model), max_size=None,
                       additional_headers={"Api-Subscription-Key": settings.sarvam_api_key})
    await ws.send(json.dumps({"type": "config", "data": {
        "model": settings.sarvam_tts_model, "language_code": "hi-IN", "speaker": "amit", "pace": 1.2,
        "speech_sample_rate": 24000, "output_audio_codec": "linear16", "min_buffer_size": 30, "max_chunk_length": 250}}))
    return ws, (time.monotonic() - t) * 1000


async def first_audio(ws, text):
    t = time.monotonic()
    await ws.send(json.dumps({"type": "text", "data": {"text": text}}))
    await ws.send(json.dumps({"type": "flush"}))
    first, total = None, 0
    async for raw in ws:
        m = json.loads(raw)
        if m.get("type") == "audio":
            first = first or (time.monotonic() - t) * 1000
            total += len(base64.b64decode(m["data"]["audio"]))
        elif m.get("type") == "event" and m["data"].get("event_type") == "final":
            return first, (time.monotonic() - t) * 1000, total / 48000


async def main():
    for name, text in TEXTS.items():
        for rep in range(2):
            ws, conn = await open_ws()
            fa, done, secs = await first_audio(ws, text)
            await ws.close()
            print(f"{name:20s} connect+config {conn:5.0f} ms | first audio {fa:5.0f} ms | all audio {done:5.0f} ms "
                  f"for {secs:.1f} s of speech")
    ws, _ = await open_ws()                               # pre-opened, then idle 2 s (as if opened while the caller talks)
    await asyncio.sleep(2)
    fa, _, _ = await first_audio(ws, TEXTS["sentence (38)"])
    print(f"pre-opened socket, sentence: first audio {fa:.0f} ms (no connect on the critical path)")
    await ws.close()

asyncio.run(main())
