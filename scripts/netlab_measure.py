"""Transport lab caller (runs inside deploy/netlab): one scripted call over WebSocket or WebRTC, scored against the
known test tone the agent speaks (FAKE_TTS_TONE=1, 440 Hz, amplitude 8000).

What the caller experiences, per call:
  first_audio_ms   start of the call -> the agent's first audible audio
  voice_ms         how much agent voice there was (the tone, start to end)
  stall_ms         playback had nothing to play mid-voice (WebSocket: a 150 ms playback buffer ran dry)
  damaged_ms       audio arrived but wrong: lost and concealed by WebRTC, or silence inserted
  affected_pct     (stall + damaged) / voice
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import numpy as np

APP = "http://172.30.0.10:7860"
RATE, AMP, HZ = 24000, 8000.0, 440.0
FRAME = RATE // 50                          # 20 ms
JITTER_BUFFER_S = 0.15                      # the WebSocket client's playback buffer (web/playout.js uses ~0.1-0.2 s)
LISTEN_S = 14.0


def tone_ok(frames: np.ndarray) -> np.ndarray:
    """Per 20 ms frame: does it contain the test tone at (nearly) full strength?"""
    t = np.arange(FRAME) / RATE
    ref = np.exp(-2j * np.pi * HZ * t)
    amp = np.abs(frames.astype(float) @ ref) * 2 / FRAME
    return amp >= 0.6 * AMP


def score(pcm: np.ndarray) -> tuple[int, int, int]:
    """(voice frames, damaged frames, first voice frame index) of a received/played signal."""
    n = len(pcm) // FRAME
    if n == 0:
        return 0, 0, -1
    ok = tone_ok(pcm[:n * FRAME].reshape(n, FRAME))
    idx = np.flatnonzero(ok)
    if not len(idx):
        return 0, 0, -1
    region = ok[idx[0]:idx[-1] + 1]
    return len(region), int((~region).sum()), int(idx[0])


async def ws_call() -> dict:
    import websockets
    chunks: list[tuple[float, bytes]] = []
    t0 = time.monotonic()
    async with websockets.connect(f"ws://172.30.0.10:7860/ws", max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "mode": "buyer_qualification", "scenario": "PVC Pipe"}))

        async def mic():
            while True:
                await ws.send(b"\x00\x00" * 512)
                await asyncio.sleep(0.032)

        async def recv():
            async for m in ws:
                if isinstance(m, bytes):
                    chunks.append((time.monotonic() - t0, m))
        tasks = [asyncio.create_task(mic()), asyncio.create_task(recv())]
        await asyncio.sleep(LISTEN_S)
        for t in tasks:
            t.cancel()
    if not chunks:
        return {"transport": "websocket", "error": "no audio"}
    # play it like the browser: start JITTER_BUFFER_S after the first byte, then real time; when the next audio has
    # not arrived yet, the speaker plays silence (a stall) and the timeline slips
    played, stall_s, stalls = [], 0.0, 0
    clock = chunks[0][0] + JITTER_BUFFER_S
    for arrived, data in chunks:
        if arrived > clock + 1e-3 and played:
            gap = arrived - clock
            stall_s += gap
            stalls += 1
            played.append(np.zeros(int(gap * RATE), np.int16))
            clock = arrived
        a = np.frombuffer(data, np.int16)
        played.append(a)
        clock += len(a) / RATE
    pcm = np.concatenate(played)
    voice, damaged, first = score(pcm)
    first_audio = chunks[0][0] + JITTER_BUFFER_S + max(first, 0) * 0.02
    return {"transport": "websocket", "first_audio_ms": round(first_audio * 1000), "voice_ms": voice * 20,
            "stall_ms": round(stall_s * 1000), "stalls": stalls, "damaged_ms": damaged * 20 - round(stall_s * 1000) if damaged * 20 > stall_s * 1000 else 0}


async def webrtc_call() -> dict:
    import httpx
    from livekit import rtc
    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=20) as c:
        s = (await c.post(f"{APP}/api/livekit/session", json={"mode": "buyer_qualification", "scenario": "PVC Pipe"})).json()
    room, got = rtc.Room(), []
    first_frame = {}

    def on_track(track, pub, part):
        async def listen():
            async for ev in rtc.AudioStream(track, sample_rate=RATE, num_channels=1):
                first_frame.setdefault("t", time.monotonic() - t0)
                got.append(np.frombuffer(bytes(ev.frame.data), np.int16).copy())
        asyncio.ensure_future(listen())
    room.on("track_subscribed", on_track)
    await room.connect(s["url"], s["token"])
    src = rtc.AudioSource(16000, 1)
    await room.local_participant.publish_track(rtc.LocalAudioTrack.create_audio_track("mic", src),
                                               rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
    end = time.monotonic() + LISTEN_S
    silence = b"\x00\x00" * 320
    while time.monotonic() < end:
        await src.capture_frame(rtc.AudioFrame(silence, 16000, 1, 320))
    await room.local_participant.publish_data(json.dumps({"type": "end"}), reliable=True, topic="asha")
    await asyncio.sleep(0.3)
    await room.disconnect()
    if not got:
        return {"transport": "webrtc", "error": "no audio"}
    pcm = np.concatenate(got)
    voice, damaged, first = score(pcm)
    return {"transport": "webrtc", "first_audio_ms": round((first_frame["t"] + max(first, 0) * 0.02) * 1000),
            "voice_ms": voice * 20, "stall_ms": 0, "stalls": 0, "damaged_ms": damaged * 20}


async def main(transport: str, n: int):
    for _ in range(n):
        r = await (ws_call() if transport == "websocket" else webrtc_call())
        if r.get("voice_ms"):
            r["affected_pct"] = round(100 * (r["stall_ms"] + r["damaged_ms"]) / r["voice_ms"], 2)
        print(json.dumps(r), flush=True)
        await asyncio.sleep(1.5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--transport", choices=["websocket", "webrtc"], required=True)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    asyncio.run(main(a.transport, a.n))
    sys.stdout.flush()
