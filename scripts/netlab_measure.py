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


async def webrtc_call(prewarm: bool = False) -> dict:
    """prewarm: join first (as the console does when an agent is picked), wait for agent_ready, THEN press Start;
    first_audio_ms counts from Start, setup_ms is the background connection time the user never waits for."""
    import httpx
    from livekit import rtc
    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=20) as c:
        s = (await c.post(f"{APP}/api/livekit/session", json={"mode": "buyer_qualification", "scenario": "PVC Pipe",
                                                              "prewarm": prewarm})).json()
    room, got = rtc.Room(), []
    frame_t, ready = [], asyncio.Event()

    marks, onsets, reports = [], [], []      # the console's "heard at the ear" report, done the same way (web/app.js)

    def on_data(p):
        try:
            d = json.loads(p.data)
        except Exception:
            return
        if d.get("type") == "agent_ready":
            ready.set()
        elif d.get("type") == "seg_on_air":
            marks.append((time.monotonic(), d))

    async def report_heard():
        while True:
            for at, d in list(marks):
                heard = next((t for t in onsets if t >= at - 0.3), None)
                if heard is not None:
                    marks.remove((at, d))
                    now = time.monotonic()
                    reports.append(d["seg"])
                    await room.local_participant.publish_data(json.dumps({
                        "type": "playout", "seg": d["seg"], "gen": d["gen"], "state": "playing",
                        "played_ms": round((now - heard) * 1000), "audible_in_ms": round((heard - now) * 1000)}),
                        reliable=True, topic="asha")
            await asyncio.sleep(0.02)
    room.on("data_received", on_data)

    def on_track(track, pub, part):
        async def listen():
            async for ev in rtc.AudioStream(track, sample_rate=RATE, num_channels=1):
                a = np.frombuffer(bytes(ev.frame.data), np.int16).copy()
                now = time.monotonic()
                loud = len(a) and np.sqrt(np.mean(a.astype(float) ** 2)) > 0.01 * 32768
                if loud and (not onsets or now - quiet[0] >= 0.15) and not quiet[1]:
                    onsets.append(now)
                if not loud and quiet[1]:
                    quiet[0] = now
                quiet[1] = bool(loud)
                frame_t.append((sum(len(g) for g in got), now))   # (first sample index, arrival)
                got.append(a)
        asyncio.ensure_future(listen())
    quiet = [0.0, False]                                     # (quiet since, loud now)
    room.on("track_subscribed", on_track)
    await room.connect(s["url"], s["token"])
    reporter = asyncio.ensure_future(report_heard())
    src = rtc.AudioSource(16000, 1)
    await room.local_participant.publish_track(rtc.LocalAudioTrack.create_audio_track("mic", src),
                                               rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
    setup_ms = None
    if prewarm:
        await asyncio.wait_for(ready.wait(), 60)
        setup_ms = round((time.monotonic() - t0) * 1000)
        await asyncio.sleep(1.0)                                     # the user looks at the page, then presses Start
        t0 = time.monotonic()                                         # the clock the user feels starts here
        await room.local_participant.publish_data(json.dumps({"type": "begin"}), reliable=True, topic="asha")
    end = time.monotonic() + LISTEN_S
    silence = b"\x00\x00" * 320
    while time.monotonic() < end:
        await src.capture_frame(rtc.AudioFrame(silence, 16000, 1, 320))
    await room.local_participant.publish_data(json.dumps({"type": "end"}), reliable=True, topic="asha")
    await asyncio.sleep(0.3)
    reporter.cancel()
    await room.disconnect()
    if not got:
        return {"transport": "webrtc", "error": "no audio"}
    pcm = np.concatenate(got)
    voice, damaged, first = score(pcm)
    # the first TONE frame's arrival (silence frames arrive from the moment the track is subscribed)
    # LiveKit delivers 10 ms frames: find the delivered frame that holds the first tone sample
    first_t = None
    if first >= 0:
        want = first * FRAME
        first_t = next((t for start, t in reversed(frame_t) if start <= want), None)
    return {"transport": "webrtc-prewarm" if prewarm else "webrtc",
            "first_audio_ms": round((first_t - t0) * 1000) if first_t is not None else None, "setup_ms": setup_ms,
            "voice_ms": voice * 20, "stall_ms": 0, "stalls": 0, "damaged_ms": damaged * 20,
            "heard_reports": len(reports), "room": s.get("room")}


async def main(transport: str, n: int):
    for _ in range(n):
        try:
            r = await asyncio.wait_for(ws_call() if transport == "websocket" else
                                       webrtc_call(prewarm=transport == "webrtc-prewarm"), 120)
        except Exception as e:                       # one bad call is a data point, not the end of the lab
            r = {"transport": transport, "error": f"{type(e).__name__}: {str(e)[:120]}"}
        if r.get("voice_ms"):
            r["affected_pct"] = round(100 * (r["stall_ms"] + r["damaged_ms"]) / r["voice_ms"], 2)
        print(json.dumps(r), flush=True)
        await asyncio.sleep(1.5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--transport", choices=["websocket", "webrtc", "webrtc-prewarm"], required=True)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    asyncio.run(main(a.transport, a.n))
    sys.stdout.flush()
