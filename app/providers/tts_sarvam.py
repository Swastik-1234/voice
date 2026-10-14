"""Sarvam Bulbul streaming TTS (India-native voices; same vendor as the Sarvam LLM; data processed in India).

Protocol (wss://api.sarvam.ai/text-to-speech/ws): a config message, then text chunks, then a flush. Audio
comes back as base64 MP3 segments, which we decode to PCM16 at our pipeline rate so the rest of the system
(barge-in, recording, browser playback) is unchanged. A "final" event marks the end of the reply.
One WebSocket per reply keeps cancellation trivial: closing the socket stops generation (barge-in).
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging

import miniaudio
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


def mp3_to_pcm16(mp3: bytes, rate: int, keep_lead_ms: int = 30, keep_tail_ms: int = 90) -> bytes:
    """Decode one MP3 segment and trim its edge silence. Each segment carries encoder padding plus Bulbul's own
    lead-in/tail silence; concatenated as-is they create 300-500 ms gaps inside a sentence (choppy, robotic)."""
    d = miniaudio.decode(mp3, output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1, sample_rate=rate)
    x = np.asarray(d.samples, dtype=np.int16)
    if len(x) == 0:
        return b""
    env = np.abs(x.astype(np.int32))
    voiced = np.nonzero(env > 400)[0]
    if len(voiced) == 0:
        return b""
    a = max(0, voiced[0] - rate * keep_lead_ms // 1000)
    b = min(len(x), voiced[-1] + rate * keep_tail_ms // 1000)
    return x[a:b].tobytes()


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
        self._ready = asyncio.Event()
        self._task = asyncio.create_task(self._open())

    async def _open(self):
        try:
            self.ws = await connect(URL.format(model=settings.sarvam_tts_model), max_size=None,
                                    additional_headers={"Api-Subscription-Key": settings.sarvam_api_key})
            await self.ws.send(json.dumps({"type": "config", "data": {
                "model": settings.sarvam_tts_model, "language_code": "hi-IN", "speaker": self.speaker, "pace": settings.sarvam_tts_pace,
                "speech_sample_rate": settings.tts_sample_rate, "output_audio_codec": "mp3", "output_audio_bitrate": "64k",
                "min_buffer_size": 60, "max_chunk_length": 250}}))   # bigger chunks = continuous prosody
            self._ready.set()
            async for raw in self.ws:
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "audio":
                    pcm = mp3_to_pcm16(base64.b64decode(msg["data"]["audio"]), settings.tts_sample_rate)
                    self._t += len(pcm) / 2 / settings.tts_sample_rate
                    self.queue.put_nowait(pcm)
                elif kind == "event" and msg.get("data", {}).get("event_type") == "final":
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

    async def end_text(self) -> None:
        await self._ready.wait()
        if self.ws and not self.error and not self.cancelled:
            await self.ws.send(json.dumps({"type": "flush"}))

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
