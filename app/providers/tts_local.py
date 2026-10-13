"""Offline TTS: Kokoro-82M (Apache-2.0) Hindi voices, on-device (~0.25 real-time factor on an M4 CPU).

Streaming model: each phrase pushed by the orchestrator is synthesised in a worker thread as soon as it
arrives, so the first phrase is audible while the LLM is still writing the rest - same contract as the
cloud TTS (push_text / end_text / audio / cancel).
"""
from __future__ import annotations

import asyncio
import logging
import sys
import types

import numpy as np

from app.config import settings
from app.providers.base import TTS, TTSStream

log = logging.getLogger("tts.local")
_DONE = object()
_pipeline = None


def pipeline():
    """Lazy, process-wide Kokoro pipeline. misaki imports its English G2P (and spaCy) even for Hindi;
    spaCy has no wheel for py3.13/arm64, so it is stubbed - the English path is never used here."""
    global _pipeline
    if _pipeline is None:
        sys.modules.setdefault("spacy", types.ModuleType("spacy"))
        from kokoro import KPipeline
        _pipeline = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M")
    return _pipeline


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
                audio = await asyncio.to_thread(self._synth, text)
            except Exception as e:
                log.error("kokoro failed: %s", e)
                continue
            if self.cancelled:
                break
            dur = len(audio) / settings.tts_sample_rate
            words = text.split()
            for i, w in enumerate(words):   # Kokoro gives no word timings here: spread words evenly
                self.word_timestamps.append((w, self._t + dur * i / len(words), self._t + dur * (i + 1) / len(words)))
            self._t += dur
            pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
            for i in range(0, len(pcm), 9600):            # ~200 ms chunks, like a network stream
                self.queue.put_nowait(pcm[i:i + 9600])
        self.queue.put_nowait(_DONE)

    def _synth(self, text: str) -> np.ndarray:
        chunks = [a.numpy() for _, _, a in pipeline()(text, voice=self.voice)]
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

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
    async def new_stream(self, voice_id: str, language: str = "hi") -> LocalTTSStream:
        await asyncio.to_thread(pipeline)       # first call loads the model off the event loop
        return LocalTTSStream(VOICE_MAP.get(voice_id, "hf_alpha"))
