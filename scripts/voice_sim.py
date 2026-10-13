"""Drive a REAL call against the running server with a synthetic caller voice.

The caller's lines are synthesised with a different TTS voice, resampled to 16 kHz and streamed
in real time (32 ms frames, with silence in between), exactly like a browser mic. This tests
the whole pipeline - VAD, STT, endpointing, LLM, TTS, barge-in - with audio, not text.

usage: python scripts/voice_sim.py buyer_qualification "PVC Pipe" [--barge]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import numpy as np
from websockets.asyncio.client import connect

sys.path.insert(0, ".")
from app.providers.tts_cartesia import CartesiaTTS  # noqa: E402

CALLER_VOICE = "910fb75e-1d20-4840-ac63-ac6b26a71bdc"   # "Dev", male Hindi
SCRIPTS = {
    "buyer_qualification": [
        "Haan ji, boliye.",
        "Haan mujhe PVC pipe chahiye, chaar inch wala.",
        "Dhai hazaar meter chahiye.",
        "Haan sahi hai. Delivery Indore mein chahiye, agle hafte tak.",
        "Apne factory ke use ke liye hai.",
        "Theek hai, dhanyavaad.",
    ],
    "trainer": [
        "Namaste sir, main Rahul bol raha hoon IndiaMART se. Kya aap Ramesh ji bol rahe hain?",
        "Sir aap abhi buyers kahan se laate hain, aur pehle IndiaMART ka experience kaisa raha?",
        "Achha, matlab leads relevant nahi the. Aapko kis tarah ke buyers chahiye, bulk wale?",
        "Hum category aur quantity filter laga sakte hain, sirf hazaar meter se upar ke buyers. Aapka budget kitna hai?",
        "TrustSEAL plan pachpan hazaar ka hai, kya main aapko WhatsApp par details bhej doon?",
    ],
}


async def synth(tts: CartesiaTTS, text: str) -> np.ndarray:
    s = await tts.new_stream(CALLER_VOICE, "hi")
    await s.push_text(text)
    await s.end_text()
    pcm = b"".join([a async for a in s.audio()])
    x = np.frombuffer(pcm, np.int16).astype(np.float32)
    n = int(len(x) * 16000 / 24000)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)


async def main(mode: str, scenario: str | None, barge: bool, url: str):
    tts = CartesiaTTS()
    lines = SCRIPTS[mode]
    audio = [await synth(tts, l) for l in lines]
    await tts.close()

    state = {"s": "thinking", "agent_turns": 0, "done": False}
    silence = np.zeros(512, np.int16).tobytes()
    async with connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "mode": mode, "scenario": scenario}))

        async def reader():
            async for m in ws:
                if isinstance(m, bytes):
                    continue
                e = json.loads(m)
                t = e["type"]
                if t == "state":
                    state["s"] = e["state"]
                elif t == "agent_text":
                    state["agent_turns"] += 1
                    print(f"  AI{' (interrupted)' if e['interrupted'] else ''}: {e['text']}")
                elif t == "user_final":
                    print(f"CALLER (asr {e['confidence']}): {e['text']}")
                elif t == "metrics":
                    print(f"     ⏱  endpoint {e['endpoint_ms']} | llm ttft {e['llm_ttft_ms']} | tts ttfb {e['tts_ttfb_ms']}"
                          f" | voice→voice {e['voice_to_voice_ms']} ms")
                elif t == "event":
                    print(f"     ⚑ {e['kind']}")
                elif t == "slots":
                    state["slots"] = e["slots"]
                elif t == "scorecard":
                    state["scorecard"] = e
                    return

        rd = asyncio.create_task(reader())

        async def stream(x: np.ndarray):
            for i in range(0, len(x), 512):
                await ws.send(x[i:i + 512].tobytes())
                await asyncio.sleep(0.032)

        async def wait_listening(min_turns: int, timeout=25):
            t0 = time.time()
            while not (state["s"] == "listening" and state["agent_turns"] >= min_turns) and time.time() - t0 < timeout:
                await ws.send(silence)
                await asyncio.sleep(0.032)
            for _ in range(10):                  # a beat of silence like a human
                await ws.send(silence)
                await asyncio.sleep(0.032)

        for i, x in enumerate(audio):
            if barge and i == 2:
                # start talking ~1 s into the agent's reply -> must interrupt it
                while state["s"] != "speaking":
                    await ws.send(silence)
                    await asyncio.sleep(0.032)
                for _ in range(30):
                    await ws.send(silence)
                    await asyncio.sleep(0.032)
            else:
                await wait_listening(i + 1)
            await stream(x)
        await wait_listening(len(audio) + 1)
        await ws.send(json.dumps({"type": "end"}))
        try:
            await asyncio.wait_for(rd, 90)
        except asyncio.TimeoutError:
            print("no scorecard")
    print("\nFINAL SLOTS:", json.dumps(state.get("slots"), ensure_ascii=False))
    sc = state.get("scorecard", {})
    print("SPEECH:", json.dumps(sc.get("speech"), ensure_ascii=False))
    j = sc.get("judge", {})
    print("JUDGE overall:", j.get("overall"), "| outcome:", j.get("outcome"), "|", j.get("summary"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("scenario", nargs="?")
    ap.add_argument("--barge", action="store_true")
    ap.add_argument("--url", default="ws://localhost:8765/ws")
    a = ap.parse_args()
    asyncio.run(main(a.mode, a.scenario, a.barge, a.url))
