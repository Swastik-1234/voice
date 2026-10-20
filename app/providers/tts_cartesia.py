"""Cartesia streaming TTS over one persistent WebSocket.

Each agent reply gets its own context_id. Text is pushed in phrase-sized pieces with
continue=true so prosody flows across pieces, and the reply can be cancelled mid-sentence
(barge-in) by sending {"context_id": ..., "cancel": true}.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from websockets.protocol import State

from app.config import settings
from app.providers.base import TTS, TTSStream

log = logging.getLogger("tts.cartesia")
_DONE = object()


class CartesiaTTSStream(TTSStream):
    def __init__(self, tts: "CartesiaTTS", voice_id: str, language: str):
        self.tts = tts
        self.voice_id = voice_id
        self.language = language
        self.context_id = str(uuid.uuid4())
        self.queue: asyncio.Queue = asyncio.Queue()
        self.word_timestamps: list[tuple[str, float, float]] = []
        self.cancelled = False
        self.pushed = False
        self.error: str | None = None

    def _req(self, text: str, cont: bool) -> str:
        return json.dumps({
            "model_id": settings.cartesia_model,
            "transcript": text,
            "voice": {"mode": "id", "id": self.voice_id},
            "language": self.language,
            "context_id": self.context_id,
            "output_format": {"container": "raw", "encoding": "pcm_s16le",
                              "sample_rate": settings.tts_sample_rate},
            "continue": cont,
            "add_timestamps": True,
        })

    async def push_text(self, text: str) -> None:
        if not self.cancelled and text.strip():
            self.pushed = True
            await self.tts.ws.send(self._req(text, True))

    async def end_text(self) -> None:
        if self.cancelled:
            return
        if not self.pushed:                 # nothing to say: an empty context is a 400 from Cartesia
            self.queue.put_nowait(_DONE)
            return
        await self.tts.ws.send(self._req("", False))

    async def audio(self):
        while True:
            item = await self.queue.get()
            if item is _DONE:
                return
            yield item

    async def cancel(self) -> None:
        if self.cancelled:
            return
        self.cancelled = True
        try:
            await self.tts.ws.send(json.dumps({"context_id": self.context_id, "cancel": True}))
        except Exception:
            pass
        self.queue.put_nowait(_DONE)

    def spoken_text_until(self, seconds: float) -> str:
        """Words actually played before `seconds` of audio: used to trim history on barge-in."""
        return " ".join(w for w, start, _ in self.word_timestamps if start < seconds)


class CartesiaTTS(TTS):
    """Holds one WebSocket per call and routes incoming messages to the right reply stream."""
    out_of_credit = False        # class-level: once Cartesia says 402, every later call skips it straight away

    def __init__(self):
        self.ws = None
        self.streams: dict[str, CartesiaTTSStream] = {}
        self._reader: asyncio.Task | None = None

    async def connect(self):
        q = urlencode({"cartesia_version": settings.cartesia_version})
        try:
            self.ws = await self._connect(q)
        except Exception as e:
            if "402" in str(e):
                CartesiaTTS.out_of_credit = True
            raise
        self._reader = asyncio.create_task(self._read_loop())

    async def _connect(self, q):
        return await connect(f"wss://api.cartesia.ai/tts/websocket?{q}",
                                additional_headers={"X-API-Key": settings.cartesia_api_key,
                                                    "Cartesia-Version": settings.cartesia_version},
                             max_size=None)

    async def _read_loop(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                s = self.streams.get(msg.get("context_id"))
                if s is None or s.cancelled:
                    continue
                t = msg.get("type")
                if t == "chunk" and msg.get("data"):
                    s.queue.put_nowait(base64.b64decode(msg["data"]))
                elif t == "timestamps":
                    wt = msg.get("word_timestamps") or {}
                    s.word_timestamps += list(zip(wt.get("words", []), wt.get("start", []), wt.get("end", [])))
                elif t == "done":
                    s.queue.put_nowait(_DONE)
                elif t == "error":
                    log.error("cartesia error: %s", msg)
                    s.error = str(msg.get("error") or msg)[:200]
                    if msg.get("status_code") == 402:
                        CartesiaTTS.out_of_credit = True
                    s.queue.put_nowait(_DONE)
        except Exception as e:
            log.info("cartesia reader stopped: %s", e)
            for s in self.streams.values():
                s.queue.put_nowait(_DONE)

    async def new_stream(self, voice_id: str, language: str = "hi", pace: float | None = None) -> CartesiaTTSStream:
        if self.ws is None or self.ws.state is not State.OPEN:
            await self.connect()
        s = CartesiaTTSStream(self, voice_id.split(":")[-1], language)     # "speaker:fallback" -> fallback
        self.streams[s.context_id] = s
        return s

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        if self.ws:
            await self.ws.close()
