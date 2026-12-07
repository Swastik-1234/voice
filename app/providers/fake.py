"""Fake providers (no network, no paid APIs, deterministic): the test suite, and PROVIDERS=fake for infrastructure
drills (docker compose with real Postgres/Redis/MinIO, every AI call scripted, ₹0)."""
from __future__ import annotations

import asyncio

from app.providers.base import LLM, STTStream, TTS, TTSStream, TranscriptEvent


class FakeSTT(STTStream):
    def __init__(self, on_event, keyterms=None):
        super().__init__(on_event)
        self.finalized = 0

    async def start(self): ...
    async def send_audio(self, pcm16: bytes): ...

    async def finalize(self):
        self.finalized += 1

    async def close(self): ...


class FakeLLM(LLM):
    """Streams a scripted reply (or the reply chosen by `fn(messages)`), word by word."""
    def __init__(self, reply: str = "जी, ठीक है।", fn=None):
        self.reply, self.fn, self.calls = reply, fn, []

    async def stream(self, messages, **kw):
        self.calls.append(messages)
        text = self.fn(messages) if self.fn else self.reply
        for w in text.split(" "):
            await asyncio.sleep(0)
            yield w + " "

    async def complete_json(self, messages, **kw):
        return {}


class FakeTTSStream(TTSStream):
    def __init__(self):
        self.texts, self.q, self.cancelled = [], asyncio.Queue(), False

    async def push_text(self, text):
        self.texts.append(text)
        self.q.put_nowait(b"\x00\x01" * 2400)        # 0.1 s of 24 kHz audio per pushed segment

    async def end_text(self):
        self.q.put_nowait(None)

    async def audio(self):
        while True:
            x = await self.q.get()
            if x is None:
                return
            yield x

    async def cancel(self):
        self.cancelled = True
        self.q.put_nowait(None)

    def spoken_text_until(self, seconds):
        return " ".join(self.texts)


class FakeTTS(TTS):
    def __init__(self):
        self.streams = []

    async def new_stream(self, voice_id, language="hi", pace=None):
        s = FakeTTSStream()
        s.pace = pace
        self.streams.append(s)
        return s


CALLER_LINES = ["हाँ जी बोलिए", "पीवीसी पाइप चाहिए चार इंच", "ढाई हज़ार मीटर", "हाँ सही है", "इंदौर में", "अगले हफ्ते तक"]


class ScriptedSTT(STTStream):
    """PROVIDERS=fake: 'hears' the next scripted caller line after every ~1.5 s of line audio (any audio, even
    silence), so a drill client only has to stream frames."""
    EVERY_BYTES = 16000 * 2 * 3 // 2

    def __init__(self, on_event, keyterms=None):
        super().__init__(on_event)
        self.bytes, self.said = 0, 0

    async def start(self): ...

    async def send_audio(self, pcm16: bytes):
        self.bytes += len(pcm16)
        if self.bytes >= (self.said + 1) * self.EVERY_BYTES and self.said < len(CALLER_LINES):
            text = CALLER_LINES[self.said]
            self.said += 1
            await self.on_event(TranscriptEvent(text=text, is_final=True, confidence=0.93))

    async def finalize(self): ...
    async def close(self): ...
