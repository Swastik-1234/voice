"""Deepgram streaming STT over a raw WebSocket (no SDK, so every message is visible).

nova-3 + language=multi handles Hindi-English code-switching ("500 piece chahiye, rate kya hai").
We still do our OWN end-of-turn decision in the orchestrator; Deepgram's speech_final is only one signal.

Resilience: if Deepgram closes the socket mid-call (network blip, server-side close), we reconnect
automatically and shift the new connection's word timestamps by the audio already sent, so the
caller-side timeline (near-field gating, de-duplication) stays continuous.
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
        self.closing = False
        self.audio_s = 0.0          # seconds of audio sent over the whole call
        self.time_offset = 0.0      # audio_s at the moment the current connection opened
        self.reconnects = 0
        self._reconnecting = False

    def _url(self) -> str:
        params = [
            ("model", settings.deepgram_model),
            ("language", settings.deepgram_language),
            ("encoding", "linear16"),
            ("sample_rate", settings.mic_sample_rate),
            ("channels", 1),
            ("interim_results", "true"),
            ("punctuate", "true"),
            # Measured on 150 held-out Hinglish clips (training/asr/eval_deepgram.py): smart_format + boosting
            # "PVC Pipe" gave 51% quantity accuracy (27x "पीस"->"Pipe", "₹" inserted into quantities);
            # numerals + safe keyterms gave 70.6% with equal product/city accuracy.
            ("smart_format", "false"),
            ("numerals", "true"),
            ("endpointing", 100),           # we decide end-of-turn ourselves; this only makes Deepgram hand over text sooner (0.6 -> 0.4 s)
            ("vad_events", "true"),
        ]
        # Keyterm prompting biases recognition toward domain words (product names, units, cities):
        # a cheap fix for IndiaMART's "similar-sounding product term" failure mode.
        for t in self.keyterms[:50]:
            params.append(("keyterm", t))
        return "wss://api.deepgram.com/v1/listen?" + urlencode(params)

    async def start(self) -> None:
        self.ws = await connect(self._url(), max_size=None,
                                additional_headers={"Authorization": f"Token {settings.deepgram_api_key}"})
        self.time_offset = self.audio_s
        self._reader = asyncio.create_task(self._read_loop(self.ws))
        if self._keepalive is None:
            self._keepalive = asyncio.create_task(self._keepalive_loop())

    async def _keepalive_loop(self):
        while not self.closing:
            await asyncio.sleep(5)
            try:
                await self.ws.send(json.dumps({"type": "KeepAlive"}))
            except Exception:
                pass

    async def _read_loop(self, ws):
        try:
            async for raw in ws:
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind != "Results":
                    if kind not in ("SpeechStarted", "UtteranceEnd", "Metadata"):
                        log.warning("deepgram message: %s", str(msg)[:300])
                    continue
                alt = msg["channel"]["alternatives"][0]
                text = alt.get("transcript", "").strip()
                if not text and not msg.get("is_final"):
                    continue
                words = [{**w, "start": w["start"] + self.time_offset, "end": w["end"] + self.time_offset}
                         for w in alt.get("words", [])]
                try:
                    await self.on_event(TranscriptEvent(
                        text=text, is_final=bool(msg.get("is_final")), speech_final=bool(msg.get("speech_final")),
                        confidence=float(alt.get("confidence", 1.0)), words=words))
                except Exception:
                    log.exception("transcript handler failed")   # never let a handler bug kill STT
            log.warning("deepgram closed: code=%s reason=%s", ws.close_code, ws.close_reason)
        except Exception as e:
            log.warning("deepgram reader error: %r", e)
        if not self.closing and ws is self.ws:
            await self._reconnect()

    async def _reconnect(self):
        if self._reconnecting:
            return
        self._reconnecting = True
        for attempt in range(5):
            try:
                await asyncio.sleep(0.2 * (attempt + 1))
                await self.start()
                self.reconnects += 1
                log.warning("deepgram reconnected (#%d) at audio t=%.1fs", self.reconnects, self.audio_s)
                break
            except Exception as e:
                log.warning("deepgram reconnect failed: %r", e)
        self._reconnecting = False

    async def send_audio(self, pcm16: bytes) -> None:
        self.audio_s += len(pcm16) / 2 / settings.mic_sample_rate
        if self.ws and not self._reconnecting:
            try:
                await self.ws.send(pcm16)
            except Exception:
                if not self.closing:
                    asyncio.create_task(self._reconnect())

    async def rescue(self, pcm16: bytes) -> tuple[str, float]:
        return await transcribe_clip(pcm16)

    async def finalize(self) -> None:
        if self.ws:
            try:
                await self.ws.send(json.dumps({"type": "Finalize"}))
            except Exception:
                pass

    async def close(self) -> None:
        self.closing = True
        if self._keepalive:
            self._keepalive.cancel()
        if self.ws:
            try:
                await self.ws.send(json.dumps({"type": "CloseStream"}))
                await self.ws.close()
            except Exception:
                pass
        if self._reader:
            self._reader.cancel()


async def transcribe_clip(pcm16: bytes) -> tuple[str, float]:
    """Second chance for a short answer the STREAM missed. Measured on a live call: nova-3 streaming returned
    nothing for a lone "हां" right after the agent spoke (the call sat silent for 23 s); batch mode on the
    same 1 s clip got it with 0.88 confidence. Costs ~2 s, so it runs only when the stream stays empty."""
    import io
    import wave

    import httpx
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(settings.mic_sample_rate)
        w.writeframes(pcm16)
    params = [("model", settings.deepgram_model), ("language", settings.deepgram_language), ("numerals", "true"),
              ("punctuate", "true")]
    async with httpx.AsyncClient(timeout=8) as c:
        r = await c.post("https://api.deepgram.com/v1/listen", params=params, content=buf.getvalue(),
                         headers={"Authorization": f"Token {settings.deepgram_api_key}", "Content-Type": "audio/wav"})
    alt = r.json()["results"]["channels"][0]["alternatives"][0]
    return alt.get("transcript", "").strip(), float(alt.get("confidence", 0))
