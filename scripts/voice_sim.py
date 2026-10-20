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
from app.providers.tts_fallback import FallbackTTS  # noqa: E402

CALLER_VOICE = "910fb75e-1d20-4840-ac63-ac6b26a71bdc"   # "Dev", male Hindi
BACKGROUND_VOICE = "6b02ffe5-e3cb-48c0-a023-c72f85953375"  # "Sneha" - someone else talking in the room
BACKGROUND_LINES = ["Arre suno, chai banaoge kya?", "Kal market chalna hai, yaad rakhna.", "Woh charger kahan rakha hai?"]
SCRIPTS = {
    "buyer_qualification": [
        "Haan.",
        "Haan mujhe PVC pipe chahiye, chaar inch wala.",
        "Dhai hazaar meter chahiye.",
        "Haan sahi hai. Delivery Indore mein chahiye, agle hafte tak.",
        "Apne factory ke use ke liye hai.",
        "Theek hai, dhanyavaad.",
    ],
    "seller_pitch": [      # the caller lines from a real call where the agent monologued, invented a plan and wouldn't hang up
        "Ji haan, boliye.",
        "Main cotton ka kapda bechta hoon, mostly local customers hain.",
        "Theek hai, thoda rate kam karke bataiye.",
        "Nahi, usko aap bees hazaar karke de dijiye.",
        "Accha theek hai, abhi call cut kijiye.",
    ],
    "trainer": [
        "Namaste sir, main Rahul bol raha hoon IndiaMART se. Kya abhi do minute baat ho sakti hai?",
        "Sir pichla IndiaMART ka experience kaisa raha? Kya problem aayi thi?",
        "Sorry sir, galat leads se time waste hota hai. Ab aap minimum quantity aur state ka filter laga sakte hain.",
        "Basic Monthly plan teen hazaar rupaye mahine ka hai, teen mahine ke baad kabhi bhi band kar sakte hain.",
        "Kya kal shaam chhe baje bees minute mil sakte hain? Hamare area manager aake filters set kar denge.",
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


async def synth_voice(tts, text, voice):
    s = await tts.new_stream(voice, "hi")
    await s.push_text(text)
    await s.end_text()
    x = np.frombuffer(b"".join([a async for a in s.audio()]), np.int16).astype(np.float32)
    n = int(len(x) * 16000 / 24000)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)


class Room:
    """Background audio mixed into EVERY frame we send: a noise floor plus, if noisy, a distant talker."""
    def __init__(self, noisy: bool, background: list[np.ndarray]):
        self.noisy, self.bg, self.i, self.cur, self.pos = noisy, background, 0, None, 0
        self.rng = np.random.default_rng(0)

    def frame(self, x: np.ndarray | None = None) -> bytes:
        out = np.zeros(512, np.float32) if x is None else np.pad(x.astype(np.float32), (0, 512 - len(x)))
        if self.noisy:
            out += self.rng.normal(0, 300, 512)                      # fan / street hum
            if self.cur is None and self.rng.random() < 0.003:          # someone starts talking nearby
                self.cur, self.pos = self.bg[self.i % len(self.bg)] * 0.2, 0   # ~-14 dB: across the room
                self.i += 1
            if self.cur is not None:
                seg = self.cur[self.pos:self.pos + 512]
                out[:len(seg)] += seg
                self.pos += 512
                if self.pos >= len(self.cur):
                    self.cur = None
        return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


async def main(mode: str, scenario: str | None, barge: bool, url: str, noisy: bool = False):
    tts = FallbackTTS(CartesiaTTS())     # Kokoro if Cartesia is out of credit
    lines = SCRIPTS[mode]
    audio = [await synth(tts, l) for l in lines]
    bg = [await synth_voice(tts, l, BACKGROUND_VOICE) for l in BACKGROUND_LINES] if noisy else []
    await tts.close()
    room = Room(noisy, bg)

    state = {"s": "thinking", "agent_turns": 0, "done": False}
    from app.config import settings
    cookie = {"Cookie": f"access={settings.access_code}"} if settings.access_code else None   # ACCESS_CODE set
    async with connect(url, max_size=None, additional_headers=cookie) as ws:
        await ws.send(json.dumps({"type": "start", "mode": mode, "scenario": scenario, "source": "simulator"}))

        async def reader():
            async for m in ws:
                if isinstance(m, bytes):
                    continue
                e = json.loads(m)
                t = e["type"]
                if t == "state":
                    state["s"] = e["state"]
                elif t == "agent_text":
                    if not e["interrupted"]:
                        state["agent_turns"] += 1
                    print(f"  AI{' (interrupted)' if e['interrupted'] else ''}: {e['text']}")
                elif t == "user_final":
                    print(f"CALLER (asr {e['confidence']}): {e['text']}")
                elif t == "metrics":
                    print(f"     ⏱  endpoint {e['endpoint_ms']} | llm ttft {e['llm_ttft_ms']} | tts ttfb {e['tts_ttfb_ms']}"
                          f" | voice→voice {e['voice_to_voice_ms']} ms")
                elif t == "event":
                    print(f"     ⚑ {e['kind']} {e.get('detail', '')}")
                    state.setdefault("events", []).append(e["kind"])
                elif t == "slots":
                    state["slots"] = e["slots"]
                elif t == "scorecard":
                    state["scorecard"] = e
                    return

        rd = asyncio.create_task(reader())

        async def stream(x: np.ndarray):
            for i in range(0, len(x), 512):
                await ws.send(room.frame(x[i:i + 512]))
                await asyncio.sleep(0.032)

        async def wait_listening(min_turns: int, timeout=25):
            # wait until the agent has finished a reply to what we just said (or opening), then a beat
            min_turns = max(min_turns, state.get("agent_turns_before", 0) + 1)
            t0 = time.time()
            while not (state["s"] == "listening" and state["agent_turns"] >= min_turns) and time.time() - t0 < timeout:
                await ws.send(room.frame())
                await asyncio.sleep(0.032)
            import random
            for _ in range(int(random.uniform(0.4, 1.2) / 0.032)):   # humans answer after 0.4-1.2 s, not a fixed beat
                await ws.send(room.frame())
                await asyncio.sleep(0.032)

        for i, x in enumerate(audio):
            spoken_at = state["agent_turns"]
            if barge and i == 2:
                # start talking ~1 s into the agent's reply -> must interrupt it
                while state["s"] != "speaking":
                    await ws.send(room.frame())
                    await asyncio.sleep(0.032)
                for _ in range(30):
                    await ws.send(room.frame())
                    await asyncio.sleep(0.032)
            else:
                await wait_listening(max(1, spoken_at))
            await stream(x)
            state["agent_turns_before"] = state["agent_turns"]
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
    ev = state.get("events", [])
    print("EVENT COUNTS:", {k: ev.count(k) for k in set(ev)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("scenario", nargs="?")
    ap.add_argument("--barge", action="store_true")
    ap.add_argument("--noisy", action="store_true", help="add fan noise + a background talker")
    ap.add_argument("--url", default="ws://localhost:8765/ws")
    a = ap.parse_args()
    asyncio.run(main(a.mode, a.scenario, a.barge, a.url, a.noisy))
