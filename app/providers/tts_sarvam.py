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
# bulbul:v4 voices are personas ("<name>_<lang>_<style>"); agents and personas still name v3 speakers, translated here
V4_VOICE = {"neha": "simran_enhi_customer",          # Asha: the voice that won the blind listening test
            "aditya": "aditya_hi_conversational", "rahul": "rahul_hi_conversational", "ratan": "ratan_hi_customer_expressive",
            "kabir": "kabir_hi_conversational", "amit": "amit_hi_conversational", "kavya": "kavya_hi_conversational",
            "pooja": "roopa_hi_conversational", "simran": "simran_hi_conversation", "ritu": "ritu_hi_conversation",
            "priya": "shreya_hi_conversational", "manan": "manan_hi_conversational", "rohan": "mohit_hi_conversational"}


def v4() -> bool:
    return settings.sarvam_tts_model.startswith("bulbul:v4")


def speaker_for(name: str) -> str:
    """The speaker id the configured model accepts (a v4 persona id passes through unchanged)."""
    if not v4() or "_" in name:
        return name
    return V4_VOICE.get(name, "simran_enhi_customer")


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


def trim_tail(pcm: bytes, rate: int, keep_ms: int = 140) -> bytes:
    """...and ends it with ~300-500 ms of silence. Keep a natural short pause between segments."""
    x = np.frombuffer(pcm, np.int16)
    voiced = np.nonzero(np.abs(x.astype(np.int32)) > 300)[0]
    if len(voiced) == 0:
        return x[: rate * keep_ms // 1000].tobytes()
    return x[: min(len(x), voiced[-1] + rate * keep_ms // 1000)].tobytes()


def shorten_pauses(pcm: bytes, rate: int, max_ms: int = 260, to_ms: int = 200) -> bytes:
    """Bulbul pauses ~360-380 ms at every comma/question mark; on a phone that sounds halting. Cap internal
    silences (20 ms frames below the voice threshold) at 200 ms."""
    x = np.frombuffer(pcm, np.int16)
    f = rate // 50
    n = len(x) // f
    if n < 3:
        return pcm
    quiet = np.abs(x[: n * f].reshape(n, f).astype(np.int32)).max(1) < 300
    keep, i = [], 0
    while i < n:
        j = i
        while j < n and quiet[j]:
            j += 1
        if j > i:                                     # silence run [i, j)
            run = j - i
            keep.append(x[i * f: (i + (to_ms // 20 if run * 20 > max_ms else run)) * f])
            i = j
        else:
            keep.append(x[i * f:(i + 1) * f])
            i += 1
    keep.append(x[n * f:])
    return np.concatenate(keep).tobytes()


class SarvamTTSStream(TTSStream):
    def __init__(self, speaker: str, pace: float | None = None):
        self.speaker = speaker_for(speaker)
        self.pace = pace or settings.sarvam_tts_pace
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
        self._trail_ms = 0           # silence (ms) at the end of what we already emitted
        self._held = b""             # newest chunk, held back until we know whether it ends a segment (tail trim)
        self._ready = asyncio.Event()
        self._task = asyncio.create_task(self._open())

    async def _open(self):
        try:
            self.ws = await connect(URL.format(model=settings.sarvam_tts_model), max_size=None,
                                    additional_headers={"Api-Subscription-Key": settings.sarvam_api_key})
            await self.ws.send(json.dumps({"type": "config", "data": {
                "model": settings.sarvam_tts_model, "language_code": "hi-IN", "speaker": self.speaker, "pace": self.pace,
                "speech_sample_rate": settings.tts_sample_rate, "output_audio_codec": "linear16",
                "min_buffer_size": 30, "max_chunk_length": 250,
                **({"enable_preprocessing": True} if v4() else {})}}))      # v4: numbers and English words as printed
            self._ready.set()
            async for raw in self.ws:
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "audio":
                    pcm = base64.b64decode(msg["data"]["audio"])
                    if len(pcm) % 2:
                        pcm = pcm[:-1]
                    if self._seg_start and (not v4() or self.finals == 0):
                        # v4: only the reply's first segment (time to first audio); later lead-ins are its own pauses
                        pcm = trim_lead(pcm, settings.tts_sample_rate)
                        self._seg_start = not pcm
                    elif self._seg_start:
                        self._seg_start = False
                    if pcm:
                        self._emit(self._held)
                        self._held = pcm
                elif kind == "event" and msg.get("data", {}).get("event_type") == "final":
                    self.finals += 1
                    self._emit(trim_tail(self._held, settings.tts_sample_rate, 320 if v4() else 140) if self._held else b"")
                    self._held = b""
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
            try:
                from app.platform import health
                if self.error and not self.cancelled:
                    health.report("sarvam (tts)", self.error)
                elif self.finals:
                    health.report_ok("sarvam (tts)")
            except Exception:
                pass
            self.queue.put_nowait(_DONE)
            if self.ws:
                await self.ws.close()

    def _emit(self, pcm: bytes):
        # v3 paused ~370 ms at every comma (halting on a phone), so its pauses were capped at 200 ms. v4's pauses are
        # natural and varied: leave them alone (flattened pauses were part of what made v3 sound robotic)
        if pcm and not v4():
            pcm = shorten_pauses(pcm, settings.tts_sample_rate)
            # a pause can straddle two chunks: count the silence already played at the end of the previous one
            rate = settings.tts_sample_rate
            f = rate // 50
            x = np.frombuffer(pcm, np.int16)
            loud = np.nonzero(np.abs(x.astype(np.int32)) > 300)[0]
            lead = (loud[0] if len(loud) else len(x)) // f * 20          # ms of leading silence
            if self._trail_ms + lead > 260:
                cut = min(lead, max(0, lead - max(0, 200 - self._trail_ms))) // 20 * f
                x = x[cut:]
                loud = loud - cut if len(loud) else loud
            self._trail_ms = ((len(x) - 1 - loud[-1]) // f * 20) if len(loud) else self._trail_ms + len(x) // f * 20
            pcm = x.tobytes()
        if pcm and not self.cancelled:
            self._t += len(pcm) / 2 / settings.tts_sample_rate
            self.queue.put_nowait(pcm)

    async def push_text(self, text: str) -> None:
        # a piece with no letters or digits ("...", "—", an emoji) has nothing to say, and Bulbul rejects it with a
        # 400 that failed the whole reply on a live phone call ("must contain at least one character")
        if speakable(text) and not self.cancelled:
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


def speakable(text: str) -> bool:
    return any(c.isalnum() for c in text)


HEDGE_AFTER_S = 0.8     # live p50 first audio 362 ms, p99 1,065 ms; stalls of 5-6.6 s seen in 4 of 14 recent calls


class HedgedSarvamStream(TTSStream):
    """Bulbul occasionally stalls for seconds on one request (no error, just silence: in one call the agent ended up
    apologising for "network" trouble). If no audio has arrived HEDGE_AFTER_S after the first text, the same text
    goes to a second stream and whichever answers first is played; the other is cancelled. Normal turns are untouched
    and the extra synthesis is paid for only on stalled ones."""

    def __init__(self, speaker: str, pace: float):
        self.speaker, self.pace = speaker, pace
        self.main = SarvamTTSStream(speaker, pace)
        self.backup: SarvamTTSStream | None = None
        self.winner: SarvamTTSStream | None = None
        self.texts: list[str] = []
        self.ended = self.cancelled = self.hedged = False
        self._backup_ready = asyncio.Event()
        self._watch: asyncio.Task | None = None

    @property
    def error(self):
        return (self.winner or self.main).error

    @property
    def word_timestamps(self):
        return []

    def spoken_text_until(self, seconds: float) -> str:
        return (self.winner or self.main).spoken_text_until(seconds)

    async def push_text(self, text: str) -> None:
        if not speakable(text):
            return
        self.texts.append(text)
        if self._watch is None:
            self._watch = asyncio.create_task(self._watchdog())
        await self.main.push_text(text)
        if self.backup:
            await self.backup.push_text(text)

    async def end_text(self) -> None:
        self.ended = True
        await self.main.end_text()
        if self.backup:
            await self.backup.end_text()

    async def _watchdog(self):
        await asyncio.sleep(HEDGE_AFTER_S)
        if self.winner or self.cancelled or self.main.error:
            return
        self.hedged = True
        log.warning("bulbul: no audio %.1f s after the text, hedging with a second request", HEDGE_AFTER_S)
        b = SarvamTTSStream(self.speaker, self.pace)
        for t in self.texts:
            await b.push_text(t)
        if self.ended:
            await b.end_text()
        self.backup = b
        self._backup_ready.set()

    async def audio(self):
        ready = asyncio.create_task(self._backup_ready.wait())
        gets = {self.main: asyncio.create_task(self.main.queue.get())}
        first = None
        try:
            while first is None:
                if self.backup and self.backup not in gets:
                    gets[self.backup] = asyncio.create_task(self.backup.queue.get())
                if not gets and ready.done():
                    return                                   # both ended without audio
                waiting = set(gets.values()) | ({ready} if not ready.done() else set())
                done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                for src, t in list(gets.items()):
                    if t in done:
                        item = t.result()
                        del gets[src]
                        if item is _DONE:
                            if src is self.main and not self.backup and not self.hedged:
                                return                       # main failed outright: the local fallback takes over
                            continue
                        self.winner, first = src, item
                        break
        finally:
            ready.cancel()
            for t in gets.values():
                t.cancel()
        loser = self.backup if self.winner is self.main else self.main
        if loser:
            await loser.cancel()
        if self.hedged:
            log.info("bulbul hedge: %s request answered first", "backup" if self.winner is self.backup else "original")
        yield first
        async for chunk in self.winner.audio():
            yield chunk

    async def cancel(self) -> None:
        self.cancelled = True
        if self._watch:
            self._watch.cancel()
        await self.main.cancel()
        if self.backup:
            await self.backup.cancel()


class SarvamTTS(TTS):
    out_of_credit = False

    def __init__(self):
        self.pace = settings.sarvam_tts_pace       # per call: the caller can ask us to speak faster/slower

    def set_pace(self, delta: float) -> float:
        self.pace = round(min(1.7, max(0.8, self.pace + delta)), 2)   # a caller said "slow" at 1.5 (2026-12-07)
        return self.pace

    async def new_stream(self, voice_id: str, language: str = "hi", pace: float | None = None) -> SarvamTTSStream:
        # "<bulbul speaker>:<fallback voice id>" (per-persona voices) or a plain playbook voice id
        speaker = voice_id.split(":", 1)[0] if ":" in voice_id else VOICE_MAP.get(voice_id, "neha")
        return HedgedSarvamStream(speaker, pace or self.pace)
