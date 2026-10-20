"""Exotel Voicebot (bidirectional stream) transport: a phone call drives the same CallSession as the browser.

Protocol (Exotel "Stream and Voicebot applet" docs): JSON text frames. In: connected, start {stream_sid,
start.media_format.sample_rate, custom_parameters}, media {payload: base64 16-bit mono PCM}, dtmf, mark, stop.
Out: media {stream_sid, media.payload}, mark, clear. Audio is raw/slin at 8 kHz by default (16/24 kHz with
?sample-rate=). Outgoing chunks must be multiples of 320 bytes and at least 3,200 bytes (100 ms at 16 kHz;
Exotel's own numbers mix rates, so we use >= 100 ms AND a multiple of 320 bytes at every rate).

Why the agent's audio is paced in real time instead of sent as fast as TTS produces it: Exotel plays whatever it
has queued. Holding at most LEAD_S ahead keeps our two-stage barge-in working on the phone exactly as in the
browser: a soft pause just stops sending (only the lead already sent plays out), a confirmed interruption sends
"clear" and drops our local buffer.
"""
from __future__ import annotations

import asyncio
import base64
import json
import time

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


class ExotelBridge:
    """Adapts one Exotel stream to CallSession's interface: on_audio() in, send_json()/send_audio() out."""

    def __init__(self, ws, line_rate: int, stream_sid: str, agent_rate: int, session_rate: int = 16000):
        self.ws, self.sid, self.rate = ws, stream_sid, line_rate
        self.inbound = Resampler(line_rate, session_rate)
        self.outbound = Resampler(agent_rate, line_rate)
        self.buf = bytearray()
        self.paused = False
        self.playhead = time.monotonic()     # when everything already sent will have finished playing
        self.chunk = max(3200, int(line_rate * 2 * CHUNK_S) // 320 * 320)
        self.closed = False
        self.hangup = False          # the agent ended the call: close the stream once the goodbye has played
        self.sent_bytes = 0
        self._task = asyncio.create_task(self._pace())

    async def _send(self, d: dict):
        try:
            await self.ws.send_text(json.dumps(d))
        except Exception:
            self.closed = True

    # ---- CallSession -> phone
    async def send_audio(self, pcm: bytes):
        self.buf += self.outbound(pcm)

    async def send_json(self, d: dict):
        kind = d.get("type")
        if kind == "pause":
            self.paused = True
        elif kind == "resume":
            self.paused = False
        elif kind == "clear":
            self.buf.clear()
            self.paused = False
            self.playhead = time.monotonic()
            await self._send({"event": "clear", "stream_sid": self.sid})
        elif kind == "agent_hangup":
            self.hangup = True
        # transcripts, slots, metrics: the phone has no screen (they are still saved with the call)

    async def _pace(self):
        while not self.closed:
            now = time.monotonic()
            if not self.paused and self.buf and self.playhead - now < LEAD_S:
                n = min(len(self.buf), self.chunk)
                piece = bytes(self.buf[:n])
                del self.buf[:n]
                if len(piece) < self.chunk:                     # last piece of a reply: pad to a whole chunk
                    piece += b"\x00" * (self.chunk - len(piece))
                await self._send({"event": "media", "stream_sid": self.sid,
                                  "media": {"payload": base64.b64encode(piece).decode()}})
                self.sent_bytes += len(piece)
                self.playhead = max(self.playhead, now) + len(piece) / 2 / self.rate
                continue
            await asyncio.sleep(0.02)

    def drained(self) -> bool:
        return not self.buf and time.monotonic() >= self.playhead

    # ---- phone -> CallSession
    def decode_media(self, msg: dict) -> bytes:
        return self.inbound(base64.b64decode(msg["media"]["payload"]))

    async def close(self):
        self.closed = True
        self._task.cancel()
