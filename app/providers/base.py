"""Provider interfaces. The orchestrator only talks to these, never to a vendor SDK.

STT: push audio in, get transcript events out (streaming).
LLM: messages in, async stream of text tokens out.
TTS: text chunks in, async stream of PCM audio out; must support cancel (barge-in).
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable


@dataclass
class TranscriptEvent:
    text: str
    is_final: bool                 # this segment's text won't change any more
    speech_final: bool = False     # the provider's own end-of-utterance guess
    confidence: float = 1.0
    words: list[dict] = field(default_factory=list)   # [{word, start, end, confidence}]


class STTStream(abc.ABC):
    """One streaming recognition session for one call."""

    def __init__(self, on_event: Callable[[TranscriptEvent], Awaitable[None]]):
        self.on_event = on_event

    @abc.abstractmethod
    async def start(self) -> None: ...

    @abc.abstractmethod
    async def send_audio(self, pcm16: bytes) -> None: ...

    @abc.abstractmethod
    async def finalize(self) -> None:
        """Ask the provider to flush whatever it has heard as a final transcript now."""

    @abc.abstractmethod
    async def close(self) -> None: ...


class LLM(abc.ABC):
    @abc.abstractmethod
    def stream(self, messages: list[dict], **kw) -> AsyncIterator[str]: ...

    @abc.abstractmethod
    async def complete_json(self, messages: list[dict], **kw) -> dict: ...


class TTSStream(abc.ABC):
    """One spoken reply. Text is pushed in pieces as the LLM streams it."""

    @abc.abstractmethod
    async def push_text(self, text: str) -> None: ...

    @abc.abstractmethod
    async def end_text(self) -> None: ...

    @abc.abstractmethod
    def audio(self) -> AsyncIterator[bytes]: ...

    @abc.abstractmethod
    async def cancel(self) -> None: ...


class TTS(abc.ABC):
    @abc.abstractmethod
    async def new_stream(self, voice_id: str, language: str = "hi", pace: float | None = None) -> TTSStream: ...

    async def close(self) -> None: ...
