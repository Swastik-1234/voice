"""Held-out ASR test audio: Cartesia voices (a different TTS engine + speakers than training)."""
import asyncio, json, sys, wave
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from app.providers.tts_cartesia import CartesiaTTS

VOICES = ["a81fccdc-5595-4dfc-ae76-4de6a515b8a2", "910fb75e-1d20-4840-ac63-ac6b26a71bdc", "4877b818-c7fe-4c89-b1cf-eadf8e23da72",
          "6303e5fb-a0a7-48f9-bb1a-dd42c216dc5d", "0f14d8cb-f039-41fe-a813-a9b4bee7eed8", "53199cc1-d10d-4fe0-9129-af434b8dde20",
          "72656902-fb4b-4c31-af52-c3b68e2cae26", "00a472d9-32a2-4648-a733-f53e484a381e"]

async def main(src="data/asr/utterances_test.jsonl", out=Path("data/asr/test_audio")):
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(src)]
    tts = CartesiaTTS(); manifest = []
    for i, r in enumerate(rows):
        path = out / f"{r['id']}.wav"
        if not path.exists():
            s = await tts.new_stream(VOICES[i % len(VOICES)], "hi")
            await s.push_text(r["spoken"]); await s.end_text()
            x = np.frombuffer(b"".join([a async for a in s.audio()]), np.int16).astype(np.float32)
            y = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / 24000)), np.arange(len(x)), x).astype(np.int16)
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(y.tobytes())
        manifest.append({**r, "audio": path.name, "voice": VOICES[i % len(VOICES)]})
    await tts.close()
    (out / "manifest.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n")
    print("test clips:", len(manifest))

asyncio.run(main())
