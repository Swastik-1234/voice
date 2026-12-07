"""A phone line behind a WebSocket, shared by every telephony adapter (Exotel, Twilio, Vonage): rate conversion and
real-time pacing of the agent's audio with playback marks, so the session learns what the caller actually heard."""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque

import numpy as np

LEAD_S = 0.3            # audio sent ahead of the playhead (jitter cover vs how much plays after a soft pause)
CHUNK_S = 0.1


class Resampler:
    """Stateful rational resampler (up/down, windowed-sinc FIR), chunk boundaries continuous (no clicks)."""

    def __init__(self, src: int, dst: int):
        from math import gcd
        g = gcd(src, dst)
        self.up, self.down = dst // g, src // g
        self.passthrough = src == dst
        if self.passthrough:
            return
        n = 32 * max(self.up, self.down) + 1
        fc = 0.45 / max(self.up, self.down)                  # cutoff (cycles/sample in the upsampled domain)
        t = np.arange(n) - (n - 1) / 2
        self.h = (2 * fc * np.sinc(2 * fc * t) * np.kaiser(n, 8.0) * self.up).astype(np.float64)
        self.tail = np.zeros(n - 1)
        self.n_up = 0               # absolute index (upsampled domain) of the next upsampled input sample
        self.next = 0               # absolute index of the next output sample

    def __call__(self, pcm: bytes) -> bytes:
        if self.passthrough or not pcm:
            return pcm
        x = np.frombuffer(pcm, np.int16).astype(np.float64)
        y = np.zeros(len(x) * self.up)
        y[:: self.up] = x
        buf = np.concatenate([self.tail, y])
        base = self.n_up - len(self.tail)
        self.n_up += len(y)
        c = np.convolve(buf, self.h)[: len(buf)]
        idx = np.arange(self.next, self.n_up, self.down)
        out = c[idx - base]
        if len(idx):
            self.next = int(idx[-1]) + self.down
        self.tail = buf[-(len(self.h) - 1):]
        return np.clip(np.round(out), -32768, 32767).astype(np.int16).tobytes()


class PacedLineBridge:
    """A phone line behind a WebSocket, adapted to CallSession's interface: send_json()/send_audio() out, audio in.

    The agent's audio is paced in real time (LEAD_S ahead of the playhead) so a soft pause stops the voice almost at
    once, and after every 100 ms chunk a mark is sent; the provider echoes it when that audio has been played, and
    on_played() turns the echo into the same playout report the browser sends (seg, played_ms, audible_in_ms).
    Subclasses say how one provider frames media, marks and "clear" (Twilio, Vonage)."""
    line_rate = 8000

    def __init__(self, ws, stream_sid: str, agent_rate: int, session_rate: int = 16000, report=None):
        self.ws, self.sid = ws, stream_sid
        self.inbound = Resampler(self.line_rate, session_rate)
        self.outbound = Resampler(agent_rate, self.line_rate)
        self.queue: deque[list] = deque()           # [seg, gen, bytearray of PCM16 8 kHz] in play order
        self.seg = self.gen = None
        self.sent_ms: dict[int, float] = {}         # seg -> audio sent so far (ms)
        self.heard: dict[int, tuple[float, float]] = {}   # seg -> (played ms confirmed by the last mark, when)
        self.first_mark: set[int] = set()
        self.min_gen = 0
        self.paused = False
        self.playhead = time.monotonic()
        self.chunk = int(self.line_rate * 2 * CHUNK_S)   # 100 ms of PCM16
        self.closed = False
        self.hangup = False
        self.report = report
        self.marks_seen = 0
        self._task = asyncio.create_task(self._pace())

    async def _send(self, d: dict):
        try:
            await self.ws.send_text(json.dumps(d))
        except Exception:
            self.closed = True

    # ---- CallSession -> phone
    async def send_audio(self, pcm: bytes):
        out = self.outbound(pcm)
        if not out or self.seg is None:
            return
        if self.queue and self.queue[-1][0] == self.seg:
            self.queue[-1][2] += out
        else:
            self.queue.append([self.seg, self.gen, bytearray(out)])

    async def send_json(self, d: dict):
        kind = d.get("type")
        if kind == "seg":
            self.seg, self.gen = d["seg"], d.get("gen", 0)
        elif kind == "pause":
            self.paused = True
        elif kind == "resume":
            self.paused = False
        elif kind == "clear":
            await self._clear(d.get("gen", 0))
        elif kind == "agent_hangup":
            self.hangup = True
        # transcripts, slots, metrics: the phone has no screen (they are still saved with the call)

    async def _clear(self, gen: int):
        self.min_gen = max(self.min_gen, gen)
        self.queue.clear()
        self.paused = False
        now = time.monotonic()
        await self._send_clear()
        # what the line had played of the segment that was cut: the last confirmed mark plus the time since
        # (bounded by what had actually been sent, and by one chunk: marks arrive every 100 ms of audio)
        if self.report:
            for seg, (ms, t) in list(self.heard.items()):
                if seg in self.sent_ms and self.sent_ms[seg] > ms and self.playhead > now - 0.2:
                    played = min(self.sent_ms[seg], ms + min(now - t, CHUNK_S) * 1000)
                    await self.report({"type": "playout", "seg": seg, "played_ms": round(played), "state": "cleared"})
        self.playhead = now

    async def _pace(self):
        while not self.closed:
            now = time.monotonic()
            while self.queue and self.queue[0][1] < self.min_gen:
                self.queue.popleft()
            if not self.paused and self.queue and self.playhead - now < LEAD_S:
                seg, gen, buf = self.queue[0]
                n = min(len(buf), self.chunk)
                piece = bytes(buf[:n])
                del buf[:n]
                if not buf:
                    self.queue.popleft()
                piece = self._fit(piece)
                await self._send_media(piece)
                dur = len(piece) / 2 / self.line_rate
                self.sent_ms[seg] = self.sent_ms.get(seg, 0.0) + dur * 1000
                await self._send_mark(f"{seg}:{gen}:{round(self.sent_ms[seg])}:{round(dur * 1000)}")
                self.playhead = max(self.playhead, now) + dur
                if len(self.sent_ms) > 200:
                    for k in sorted(self.sent_ms)[:-100]:
                        self.sent_ms.pop(k, None)
                        self.heard.pop(k, None)
                continue
            await asyncio.sleep(0.02)

    def drained(self) -> bool:
        return not self.queue and time.monotonic() >= self.playhead

    # ---- provider framing (subclasses)
    def _fit(self, piece: bytes) -> bytes:
        return piece

    async def _send_media(self, pcm: bytes):
        raise NotImplementedError

    async def _send_mark(self, name: str):
        raise NotImplementedError

    async def _send_clear(self):
        raise NotImplementedError

    # ---- phone -> CallSession
    async def on_played(self, name: str):
        """The provider echoed a mark: the audio before it has been played (or flushed by a clear: those are stale)."""
        try:
            seg, gen, upto, dur = (int(x) for x in str(name).split(":"))
        except ValueError:
            return
        if gen < self.min_gen:
            return
        self.marks_seen += 1
        self.heard[seg] = (float(upto), time.monotonic())
        if not self.report:
            return
        more = any(q[0] == seg for q in self.queue) or self.sent_ms.get(seg, 0) > upto + 1
        d = {"type": "playout", "seg": seg, "gen": gen, "played_ms": upto, "state": "playing" if more else "done"}
        if seg not in self.first_mark:              # the first chunk became audible `dur` ms before its mark came back
            self.first_mark.add(seg)
            d["audible_in_ms"] = -min(upto, dur)
        await self.report(d)

    async def close(self):
        self.closed = True
        self._task.cancel()
