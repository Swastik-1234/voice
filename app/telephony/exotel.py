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

import base64

from app.telephony.line import CHUNK_S, LEAD_S, PacedLineBridge, Resampler  # noqa: F401 (re-exported)


class ExotelBridge(PacedLineBridge):
    """Exotel Voicebot stream: JSON frames, base64 16-bit PCM at the stream's rate (8/16 kHz), "mark" echoes, "clear".

    Exotel wants outgoing media in multiples of 320 bytes and at least 3,200 bytes, so a chunk is 100 ms at 16 kHz and
    200 ms at 8 kHz, and the last piece of a reply is padded with silence to a whole chunk. A mark follows every chunk;
    Exotel sends it back once the audio before it has played, which tells the session when the reply became audible
    at the caller's ear and how much of a cut reply was heard."""

    def __init__(self, ws, line_rate: int, stream_sid: str, agent_rate: int, session_rate: int = 16000, report=None,
                 marks: bool | None = None):
        self.line_rate = line_rate
        super().__init__(ws, stream_sid, agent_rate, session_rate, report)
        self.chunk = max(3200, int(line_rate * 2 * CHUNK_S) // 320 * 320)
        # Playback marks are OFF until verified on a live Exotel call (EXOTEL_MARKS=1 turns them on): with them off the
        # bridge sends exactly what worked on 2026-12-03 (paced media + clear). Phone calls after the change played
        # no audible voice; this rules the marks in or out.
        import os
        self.marks = (os.getenv("EXOTEL_MARKS", "0") == "1") if marks is None else marks
        self.media_sent = 0

    @property
    def rate(self) -> int:
        return self.line_rate

    def _fit(self, piece: bytes) -> bytes:
        return piece + b"\x00" * (self.chunk - len(piece)) if len(piece) < self.chunk else piece

    async def _send_media(self, pcm: bytes):
        self.media_sent += 1
        await self._send({"event": "media", "stream_sid": self.sid, "media": {"payload": base64.b64encode(pcm).decode()}})

    async def _send_mark(self, name: str):
        if self.marks:
            await self._send({"event": "mark", "stream_sid": self.sid, "mark": {"name": name}})

    def stats(self) -> str:
        secs = sum(self.sent_ms.values()) / 1000
        return (f"media chunks sent {self.media_sent} ({secs:.1f} s of voice), marks {'on' if self.marks else 'off'}, "
                f"mark echoes {self.marks_seen}, closed early {self.closed}")

    async def _send_clear(self):
        await self._send({"event": "clear", "stream_sid": self.sid})

    def decode_media(self, msg: dict) -> bytes:
        return self.inbound(base64.b64decode(msg["media"]["payload"]))

    async def on_mark(self, msg: dict):
        await self.on_played((msg.get("mark") or {}).get("name", ""))
