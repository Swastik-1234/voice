"""Force-close Deepgram mid-stream; transcripts must continue with a continuous word timeline."""
import asyncio, sys, wave, numpy as np, logging
sys.path.insert(0, ".")
logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")
from app.providers.stt_deepgram import DeepgramSTT
async def main():
    with wave.open("data/smoke_tts.wav") as w: x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    x = np.interp(np.linspace(0, len(x)-1, int(len(x)*16000/24000)), np.arange(len(x)), x).astype(np.int16)
    x = np.concatenate([x, np.zeros(8000, np.int16), x])          # say it twice
    async def on(ev):
        if ev.is_final and ev.text: print(f"FINAL [{ev.words[0]['start']:.2f}-{ev.words[-1]['end']:.2f}s] {ev.text}")
    stt = DeepgramSTT(on); await stt.start()
    for i in range(0, len(x), 512):
        if i // 512 == len(x) // 1024: print("--- force-closing deepgram socket ---"); await stt.ws.close()
        await stt.send_audio(x[i:i+512].tobytes()); await asyncio.sleep(0.032)
    await stt.finalize(); await asyncio.sleep(2); print("reconnects:", stt.reconnects); await stt.close()
asyncio.run(main())
