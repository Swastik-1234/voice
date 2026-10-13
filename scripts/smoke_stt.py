import asyncio, sys, wave, numpy as np, time
sys.path.insert(0, ".")
from app.providers.stt_deepgram import DeepgramSTT
async def main(path):
    with wave.open(path) as w: sr=w.getframerate(); x=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)
    n=int(len(x)*16000/sr); x=np.interp(np.linspace(0,len(x)-1,n),np.arange(len(x)),x).astype(np.int16)
    async def on(ev): print(("FINAL " if ev.is_final else "  ... "), f"{ev.confidence:.2f}", ev.text)
    stt=DeepgramSTT(on, keyterms=["IndiaMART","PVC pipe"]); await stt.start()
    for i in range(0,len(x),512):
        await stt.send_audio(x[i:i+512].tobytes()); await asyncio.sleep(0.032)
    await stt.finalize(); await asyncio.sleep(1.5); await stt.close()
asyncio.run(main(sys.argv[1]))
