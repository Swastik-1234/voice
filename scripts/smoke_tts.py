import asyncio, time, wave, sys
sys.path.insert(0, ".")
from app.providers.tts_cartesia import CartesiaTTS
async def main():
    tts = CartesiaTTS(); t0 = time.perf_counter()
    s = await tts.new_stream("a81fccdc-5595-4dfc-ae76-4de6a515b8a2", "hi")
    await s.push_text("Namaste! Main IndiaMART se bol rahi hoon. ")
    await s.push_text("Aapne 500 kg PVC pipe ke liye enquiry ki thi, sahi?")
    await s.end_text()
    buf = b""; first = None
    async for a in s.audio():
        if first is None: first = time.perf_counter() - t0
        buf += a
    print(f"first audio {first*1000:.0f} ms, total {len(buf)/2/24000:.2f}s audio")
    print("words:", s.word_timestamps[:8])
    with wave.open("data/smoke_tts.wav","wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(buf)
    await tts.close()
asyncio.run(main())
