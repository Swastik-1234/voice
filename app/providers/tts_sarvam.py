"""Sarvam Bulbul streaming TTS (India-native voices; same vendor as the Sarvam LLM; data processed in India).

Protocol (wss://api.sarvam.ai/text-to-speech/ws): a config message, then text chunks, each followed by a flush.
Audio comes back as base64 raw PCM16 (linear16) at our pipeline rate, so it is played as-is.
Two measured pitfalls this design avoids:
  * MP3 output is one continuous stream cut into ~0.36 s fragments. Decoding each fragment on its own adds
    decoder padding every 0.36 s (audible breaks mid-word). linear16 needs no decoding at all.
  * Without a flush, Bulbul holds a short sentence ("समझ गई।") until min_buffer_size characters arrive,
    i.e. until the NEXT sentence: +1.5 s of dead air. We flush after every sentence; each flush ends with a
    "final" event, so the stream is done when every flush has been answered.
One WebSocket per reply keeps cancellation trivial: closing the socket stops generation (barge-in).
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging

import numpy as np
from websockets.asyncio.client import connect

from app.config import settings
from app.providers.base import TTS, TTSStream

log = logging.getLogger("tts.sarvam")
_DONE = object()
URL = "wss://api.sarvam.ai/text-to-speech/ws?model={model}&send_completion_event=true"
# playbook voice ids (Cartesia) -> Bulbul v3 speakers
VOICE_MAP = {"a81fccdc-5595-4dfc-ae76-4de6a515b8a2": "neha",     # Asha (clearest numbers among female voices tested)
             "910fb75e-1d20-4840-ac63-ac6b26a71bdc": "aditya",   # Gurpreet
             "4877b818-c7fe-4c89-b1cf-eadf8e23da72": "rahul"}    # Ramesh


def trim_lead(pcm: bytes, rate: int, keep_ms: int = 40) -> bytes:
    """Bulbul starts every synthesised segment with ~100-250 ms of silence; between sentences that reads as a
    hesitation. Keep a short natural lead-in."""
    x = np.frombuffer(pcm, np.int16)
    voiced = np.nonzero(np.abs(x.astype(np.int32)) > 300)[0]
    if len(voiced) == 0:
        return b""
    return x[max(0, voiced[0] - rate * keep_ms // 1000):].tobytes()


class SarvamTTSStream(TTSStream):
    def __init__(self, speaker: str):
        self.speaker = speaker
        self.queue: asyncio.Queue = asyncio.Queue()
        self.cancelled = False
        self.error: str | None = None
        self.word_timestamps: list[tuple[str, float, float]] = []
        self._texts: list[str] = []
        self._t = 0.0
        self.ws = None
        self.flushes = 0             # flushes sent; each one is answered by a "final" event
        self.finals = 0
        self.ended = False
        self._seg_start = True       # next audio chunk is the first of a synthesised segment
        self._ready = asyncio.Event()
        self._task = asyncio.create_task(self._open())

    async def _open(self):
        try:
            self.ws = await connect(URL.format(model=settings.sarvam_tts_model), max_size=None,
                                    additional_headers={"Api-Subscription-Key": settings.sarvam_api_key})
            await self.ws.send(json.dumps({"type": "config", "data": {
                "model": settings.sarvam_tts_model, "language_code": "hi-IN", "speaker": self.speaker, "pace": settings.sarvam_tts_pace,
                "speech_sample_rate": settings.tts_sample_rate, "output_audio_codec": "linear16",
                "min_buffer_size": 30, "max_chunk_length": 250}}))
            self._ready.set()
            async for raw in self.ws:
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "audio":
                    pcm = base64.b64decode(msg["data"]["audio"])
                    if len(pcm) % 2:
                        pcm = pcm[:-1]
                    if self._seg_start:
                        pcm = trim_lead(pcm, settings.tts_sample_rate)
                        self._seg_start = not pcm
                    if pcm:
                        self._t += len(pcm) / 2 / settings.tts_sample_rate
                        self.queue.put_nowait(pcm)
                elif kind == "event" and msg.get("data", {}).get("event_type") == "final":
                    self.finals += 1
                    self._seg_start = True
                    if self.ended and self.finals >= self.flushes:
                        break
                elif kind == "error":
                    self.error = str(msg.get("data", {}).get("message", msg))[:200]
                    log.error("sarvam tts error: %s", self.error)
                    break
        except Exception as e:
            self.error = str(e)[:200]
            log.warning("sarvam tts failed: %s", e)
        finally:
            self._ready.set()
            self.queue.put_nowait(_DONE)
            if self.ws:
                await self.ws.close()

    async def push_text(self, text: str) -> None:
        if text.strip() and not self.cancelled:
            self._texts.append(text)
            await self._ready.wait()
            if self.ws and not self.error:
                await self.ws.send(json.dumps({"type": "text", "data": {"text": text}}))
                await self.ws.send(json.dumps({"type": "flush"}))     # speak it now, don't wait for more text
                self.flushes += 1

    async def end_text(self) -> None:
        await self._ready.wait()
        self.ended = True
        if self.ws and self.finals >= self.flushes:
            await self.ws.close()            # every segment already answered: the reader loop ends, audio() returns

    async def audio(self):
        while True:
            item = await self.queue.get()
            if item is _DONE:
                return
            yield item

    async def cancel(self) -> None:
        self.cancelled = True
        self._task.cancel()
        self.queue.put_nowait(_DONE)

    def spoken_text_until(self, seconds: float) -> str:
        """No word timings from the API: estimate by the share of audio already played."""
        words = " ".join(self._texts).split()
        if not words or not self._t:
            return ""
        return " ".join(words[: int(len(words) * min(1.0, seconds / self._t))])


class SarvamTTS(TTS):
    out_of_credit = False

    async def new_stream(self, voice_id: str, language: str = "hi") -> SarvamTTSStream:
        return SarvamTTSStream(VOICE_MAP.get(voice_id, "neha"))
