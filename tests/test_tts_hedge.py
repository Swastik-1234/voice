"""Hedged Bulbul stream: a stalled request is raced by a second one; normal turns send one request only."""
import asyncio

from app.providers import tts_sarvam
from app.providers.tts_sarvam import _DONE, HedgedSarvamStream


class FakeBulbul:
    """Stands in for SarvamTTSStream: audio arrives `delays.pop(0)` seconds after the first text."""
    delays: list = []
    made: list = []

    def __init__(self, speaker, pace):
        self.queue, self.error, self.cancelled = asyncio.Queue(), None, False
        self.delay, self.tag = FakeBulbul.delays.pop(0), len(FakeBulbul.made)
        FakeBulbul.made.append(self)
        self._t = None

    async def push_text(self, text):
        if self._t is None:
            async def later():
                await asyncio.sleep(self.delay)
                if not self.cancelled:
                    self.queue.put_nowait(bytes([self.tag]) * 4)
                    self.queue.put_nowait(_DONE)
            self._t = asyncio.create_task(later())

    async def end_text(self): ...

    async def audio(self):
        while (x := await self.queue.get()) is not _DONE:
            yield x

    async def cancel(self):
        self.cancelled = True
        self.queue.put_nowait(_DONE)

    def spoken_text_until(self, s):
        return ""


def run(delays, monkeypatch):
    monkeypatch.setattr(tts_sarvam, "SarvamTTSStream", FakeBulbul)
    monkeypatch.setattr(tts_sarvam, "HEDGE_AFTER_S", 0.1)
    FakeBulbul.delays, FakeBulbul.made = list(delays), []

    async def go():
        s = HedgedSarvamStream("amit", 1.2)
        await s.push_text("हाँ बोलो।")
        await s.end_text()
        return b"".join([c async for c in s.audio()]), s
    return asyncio.run(go())


def test_fast_request_is_not_hedged(monkeypatch):
    audio, s = run([0.02], monkeypatch)
    assert audio == b"\x00" * 4 and not s.hedged and len(FakeBulbul.made) == 1


def test_stalled_request_is_raced_and_backup_wins(monkeypatch):
    audio, s = run([2.0, 0.05], monkeypatch)                 # original stalls 2 s, backup answers in 50 ms
    assert s.hedged and audio == b"\x01" * 4 and FakeBulbul.made[0].cancelled


def test_original_can_still_win_after_hedging(monkeypatch):
    audio, s = run([0.15, 1.0], monkeypatch)                 # slow but not stalled: original arrives first
    assert s.hedged and audio == b"\x00" * 4 and FakeBulbul.made[1].cancelled


def test_only_speakable_text_reaches_bulbul():
    # a live phone call failed a whole reply: the model sent "..." and Bulbul answered 400
    from app.providers.tts_sarvam import speakable
    assert not speakable("...") and not speakable(" — ") and not speakable("😊") and not speakable("")
    assert speakable("जी") and speakable("ok") and speakable("30") and speakable("हाँ, बताइए।")
