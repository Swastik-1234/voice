"""Offline STT: Whisper (large-v3-turbo, or our Hinglish fine-tune) on Apple Silicon via MLX.

Whisper is not a streaming model, so streaming is emulated the standard way:
  - Silero VAD segments the caller's speech;
  - while they speak, the current segment is re-decoded every ~0.8 s  -> interim results;
  - when they pause (or the orchestrator calls finalize()), the segment is decoded once more -> final.
Word timestamps are shifted onto the call's audio clock, so near-field gating and de-dup keep working.
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from app.agent.entities import collapse_repeats
from app.config import settings
from app.pipeline.vad import SileroVAD
from app.providers.base import STTStream, TranscriptEvent

log = logging.getLogger("stt.whisper_local")
SR = 16000
# MLX GPU streams are per-thread: run every decode (and the startup warm-up) on ONE dedicated thread
MLX_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-whisper")


class WhisperLocalSTT(STTStream):
    def __init__(self, on_event, keyterms: list[str] | None = None):
        super().__init__(on_event)
        # Whisper's "initial prompt" is its keyword-biasing mechanism; keep it short and free of generic words
        self.prompt = ", ".join((keyterms or [])[:25])
        self.vad = SileroVAD()
        self.seg = np.zeros(0, np.float32)     # current speech segment (float32, 16 kHz)
        self.seg_start = 0.0                   # audio-clock time of the segment start
        self.audio_s = 0.0
        self.silence_ms = 0
        self.in_speech = False
        self.last_interim_at = 0.0
        self.lock = asyncio.Lock()
        self.model = settings.whisper_local_model

    async def start(self) -> None:
        pass            # weights are preloaded at server startup (app/server.py)

    def _decode(self, audio: np.ndarray) -> dict:
        import mlx_whisper
        return mlx_whisper.transcribe(audio, path_or_hf_repo=self.model, language="hi", task="transcribe",
                                      word_timestamps=True, initial_prompt=self.prompt or None,
                                      condition_on_previous_text=False, fp16=True)

    async def _emit(self, final: bool):
        if len(self.seg) < SR * 0.3:
            if final:
                self.seg = np.zeros(0, np.float32)
            return
        audio, start = self.seg.copy(), self.seg_start
        if final:   # take ownership NOW so a concurrent finalize() can't decode the same audio twice
            self.seg = np.zeros(0, np.float32)
        async with self.lock:
            try:
                res = await asyncio.get_running_loop().run_in_executor(MLX_THREAD, self._decode, audio)
            except Exception as e:
                log.error("whisper failed: %s", e)
                return
        words = [{"word": w["word"].strip(), "punctuated_word": w["word"].strip(), "start": start + w["start"],
                  "end": start + w["end"], "confidence": float(w.get("probability", 0.9))}
                 for s in res.get("segments", []) for w in s.get("words", [])]
        text = collapse_repeats(res.get("text", "").strip())      # guard against decoder loops
        conf = float(np.mean([w["confidence"] for w in words])) if words else 0.5
        if not final and len(self.seg) == 0:
            return              # this interim's audio was already finalised; drop the stale interim
        await self.on_event(TranscriptEvent(text=text, is_final=final, speech_final=final, confidence=conf, words=words))

    async def send_audio(self, pcm16: bytes) -> None:
        x = np.frombuffer(pcm16, np.int16).astype(np.float32) / 32768.0
        probs = self.vad.process(pcm16)
        speech = any(p >= settings.vad_threshold for p in probs)
        if speech:
            if not self.in_speech and len(self.seg) == 0:
                self.seg_start = self.audio_s
            self.in_speech, self.silence_ms = True, 0
        elif self.in_speech:
            self.silence_ms += int(len(x) / SR * 1000)
        if self.in_speech:
            self.seg = np.concatenate([self.seg, x])
        self.audio_s += len(x) / SR
        if self.in_speech and self.silence_ms >= 350:            # pause -> final for this segment
            self.in_speech = False
            asyncio.create_task(self._emit(final=True))
        elif settings.whisper_interim and self.in_speech and self.audio_s - self.last_interim_at >= 0.8 \
                and not self.lock.locked():
            self.last_interim_at = self.audio_s
            asyncio.create_task(self._emit(final=False))

    async def finalize(self) -> None:
        if len(self.seg):
            self.in_speech = False
            await self._emit(final=True)

    async def close(self) -> None:
        self.seg = np.zeros(0, np.float32)
