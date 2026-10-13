"""Deepgram streaming STT over a raw WebSocket (no SDK, so every message is visible).

nova-3 + language=multi handles Hindi-English code-switching ("500 piece chahiye, rate kya hai").
We still do our OWN end-of-turn decision in the orchestrator; Deepgram's speech_final is only one signal.
"""
from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urlencode

from websockets.asyncio.client import connect

from app.config import settings
from app.providers.base import STTStream, TranscriptEvent

log = logging.getLogger("stt.deepgram")


class DeepgramSTT(STTStream):
    def __init__(self, on_event, keyterms: list[str] | None = None):
        super().__init__(on_event)
        self.keyterms = keyterms or []
        self.ws = None
        self._reader: asyncio.Task | None = None
        self._keepalive: asyncio.Task | None = None

    async def start(self) -> None:
        params = [
            ("model", settings.deepgram_model),
            ("language", settings.deepgram_language),
            ("encoding", "linear16"),
            ("sample_rate", settings.mic_sample_rate),
            ("channels", 1),
            ("interim_results", "true"),
            ("punctuate", "true"),
            ("smart_format", "true"),       # "paanch sau" -> "500" where it can
            ("endpointing", 300),
            ("vad_events", "true"),
        ]
        # Keyterm prompting biases recognition toward domain words (product names, units):
        # a cheap fix for IndiaMART's "similar-sounding product term" failure mode.
        for t in self.keyterms[:50]:
            params.append(("keyterm", t))
        url = "wss://api.deepgram.com/v1/listen?" + urlencode(params)
        self.ws = await connect(url, additional_headers={"Authorization": f"Token {settings.deepgram_api_key}"},
                                max_size=None)
        self._reader = asyncio.create_task(self._read_loop())
        self._keepalive = asyncio.create_task(self._keepalive_loop())

    async def _keepalive_loop(self):
        try:
            while True:
                await asyncio.sleep(5)
                await self.ws.send(json.dumps({"type": "KeepAlive"}))
        except Exception:
            pass

    async def _read_loop(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if msg.get("type") != "Results":
                    continue
                alt = msg["channel"]["alternatives"][0]
                text = alt.get("transcript", "").strip()
                if not text and not msg.get("is_final"):
                    continue
                await self.on_event(TranscriptEvent(
                    text=text,
                    is_final=bool(msg.get("is_final")),
                    speech_final=bool(msg.get("speech_final")),
                    confidence=float(alt.get("confidence", 1.0)),
                    words=alt.get("words", []),
                ))
        except Exception as e:  # connection closed or bad frame
            log.info("deepgram reader stopped: %s", e)

    async def send_audio(self, pcm16: bytes) -> None:
        if self.ws:
            await self.ws.send(pcm16)

    async def finalize(self) -> None:
        if self.ws:
            await self.ws.send(json.dumps({"type": "Finalize"}))

    async def close(self) -> None:
        for t in (self._keepalive,):
            if t:
                t.cancel()
        if self.ws:
            try:
                await self.ws.send(json.dumps({"type": "CloseStream"}))
                await self.ws.close()
            except Exception:
                pass
        if self._reader:
            self._reader.cancel()
