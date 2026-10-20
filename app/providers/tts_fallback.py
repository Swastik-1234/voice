"""TTS with an on-device safety net: cloud TTS first, local Kokoro if the cloud fails.

If the cloud stream errors before producing ANY audio (out of credit, outage), the same text is re-synthesised
locally, so the caller still hears the reply. After a 402 the cloud TTS is skipped for the rest of the call.
"""
from __future__ import annotations

import asyncio
import logging

from app.providers.base import TTS, TTSStream
from app.providers.tts_local import LocalTTS

log = logging.getLogger("tts.fallback")


class FallbackTTSStream(TTSStream):
    def __init__(self, owner: "FallbackTTS", primary: TTSStream | None, voice_id: str, language: str):
        self.owner, self.primary, self.voice_id, self.language = owner, primary, voice_id, language
        self.texts: list[str] = []
        self.active: TTSStream | None = primary
        self.ended = False
        self._ready = asyncio.Event()          # audio() may start before the first text arrives
        if primary is not None:
            self._ready.set()

    @property
    def word_timestamps(self):
        return getattr(self.active, "word_timestamps", [])

    def spoken_text_until(self, seconds: float) -> str:
        return self.active.spoken_text_until(seconds) if self.active else ""

    async def _local(self) -> TTSStream:
        s = await self.owner.local.new_stream(self.voice_id, self.language)
        for t in self.texts:
            await s.push_text(t)
        if self.ended:
            await s.end_text()
        self._ready.set()
        return s

    async def push_text(self, text: str) -> None:
        self.texts.append(text)
        if self.active is None:
            self.active = await self._local()
        else:
            await self.active.push_text(text)

    async def end_text(self) -> None:
        self.ended = True
        if self.active is None:
            self.active = await self._local()
        await self.active.end_text()

    async def audio(self):
        await self._ready.wait()
        got = False
        async for chunk in self.active.audio():
            got = True
            yield chunk
        if not got and self.active is self.primary and getattr(self.primary, "error", None):
            log.warning("cloud TTS failed (%s); re-synthesising locally", self.primary.error)
            self.active = await self._local()
            async for chunk in self.active.audio():
                yield chunk

    async def cancel(self) -> None:
        if self.active:
            await self.active.cancel()


class FallbackTTS(TTS):
    def __init__(self, cloud: TTS):
        self.cloud, self.local = cloud, LocalTTS()


    def set_pace(self, delta: float) -> float:
        fn = getattr(self.cloud, "set_pace", None)
        return fn(delta) if fn else 1.0
    @property
    def pace(self) -> float | None:
        return getattr(self.cloud, "pace", None)

    async def new_stream(self, voice_id: str, language: str = "hi", pace: float | None = None) -> FallbackTTSStream:
        primary = None
        if not type(self.cloud).out_of_credit:
            try:
                primary = await self.cloud.new_stream(voice_id, language, pace=pace)
            except Exception as e:
                log.warning("cloud TTS unavailable: %s", e)
        return FallbackTTSStream(self, primary, voice_id, language)

    async def close(self) -> None:
        await self.cloud.close()
