"""Offline TTS client: Kokoro-82M (Apache-2.0) Hindi voices, on-device (~0.25 real-time factor on an M4 CPU).
Synthesis runs in a separate service process (app/local_tts_server.py) so PyTorch never shares a process
with MLX / onnxruntime.

Streaming model: each phrase pushed by the orchestrator is synthesised in a worker thread as soon as it
arrives, so the first phrase is audible while the LLM is still writing the rest - same contract as the
cloud TTS (push_text / end_text / audio / cancel).
"""
from __future__ import annotations

import asyncio
import logging

import httpx

from app.config import settings
from app.providers.base import TTS, TTSStream

log = logging.getLogger("tts.local")
_DONE = object()
_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(base_url=settings.local_tts_url, timeout=httpx.Timeout(30.0, connect=2.0))
    return _client


# Cartesia voice ids used by the playbooks -> nearest Kokoro Hindi voice
VOICE_MAP = {"a81fccdc-5595-4dfc-ae76-4de6a515b8a2": "hf_alpha",   # Asha / Neha (female)
             "910fb75e-1d20-4840-ac63-ac6b26a71bdc": "hm_omega",   # Gurpreet (male)
             "4877b818-c7fe-4c89-b1cf-eadf8e23da72": "hm_psi"}     # Ramesh (older male)


class LocalTTSStream(TTSStream):
    def __init__(self, voice: str):
        self.voice = voice
        self.queue: asyncio.Queue = asyncio.Queue()
        self.cancelled = False
        self.word_timestamps: list[tuple[str, float, float]] = []
        self._t = 0.0                      # seconds of audio produced so far
        self._jobs: asyncio.Queue = asyncio.Queue()
        self._worker = asyncio.create_task(self._run())

    async def _run(self):
        while True:
            text = await self._jobs.get()
            if text is None or self.cancelled:
                break
            try:
                r = await client().post("/tts", json={"text": text, "voice": self.voice})
                r.raise_for_status()
                pcm = r.content
            except Exception as e:
                log.error("local TTS service failed: %s", e)
                continue
            if self.cancelled:
                break
            dur = len(pcm) / 2 / settings.tts_sample_rate
            words = text.split()
            for i, w in enumerate(words):   # Kokoro gives no word timings here: spread words evenly
                self.word_timestamps.append((w, self._t + dur * i / len(words), self._t + dur * (i + 1) / len(words)))
            self._t += dur
            for i in range(0, len(pcm), 9600):            # ~200 ms chunks, like a network stream
                self.queue.put_nowait(pcm[i:i + 9600])
        self.queue.put_nowait(_DONE)

    async def push_text(self, text: str) -> None:
        if text.strip() and not self.cancelled:
            await self._jobs.put(text.strip())

    async def end_text(self) -> None:
        await self._jobs.put(None)

    async def audio(self):
        while True:
            item = await self.queue.get()
            if item is _DONE:
                return
            yield item

    async def cancel(self) -> None:
        self.cancelled = True
        self._worker.cancel()
        self.queue.put_nowait(_DONE)

    def spoken_text_until(self, seconds: float) -> str:
        return " ".join(w for w, start, _ in self.word_timestamps if start < seconds)


class LocalTTS(TTS):
    async def new_stream(self, voice_id: str, language: str = "hi", pace: float | None = None) -> LocalTTSStream:
        return LocalTTSStream(VOICE_MAP.get(voice_id.split(":")[-1], "hf_alpha"))     # "speaker:fallback" -> fallback
