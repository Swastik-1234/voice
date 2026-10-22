"""LLM first-token hedge: a stalled first model is raced by the second; a fast first model is never hedged."""
import asyncio

from app.providers.llm_openai import ChainLLM


class Member:
    def __init__(self, name, delay, text, fail=False):
        self.name, self.provider, self.delay, self.text, self.fail, self.started = name, "x", delay, text, fail, False

    async def stream(self, messages, **kw):
        self.started = True
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("500 server error")
        for w in self.text.split(" "):
            yield w + " "


def run(members, hedge=0.1):
    c = ChainLLM(members)
    c.hedge_s = hedge

    async def go():
        return "".join([t async for t in c.stream([{"role": "user", "content": "hi"}])]).strip(), c.last_used
    return asyncio.run(go())


def test_fast_first_model_is_not_hedged():
    a, b = Member("sarvam", 0.01, "हाँ बोलो, क्या है भाई साहब?"), Member("groq", 0.0, "backup reply here.")
    out, used = run([a, b])
    assert used == "sarvam" and out.startswith("हाँ बोलो") and not b.started


def test_stalled_first_model_loses_to_backup():
    a, b = Member("sarvam", 2.0, "late reply that nobody hears."), Member("groq", 0.01, "हाँ जी, बोलिए, क्या काम है?")
    out, used = run([a, b])
    assert used == "groq" and out.startswith("हाँ जी")


def test_first_model_error_falls_through_immediately():
    a, b = Member("sarvam", 0.0, "", fail=True), Member("groq", 0.0, "फिर से इंडियामार्ट? बोलो।")
    out, used = run([a, b], hedge=5.0)
    assert used == "groq" and "इंडियामार्ट" in out


def test_model_that_keeps_losing_is_skipped():
    slow, fast = Member("mlx", 0.5, "देर से जवाब।"), Member("groq", 0.0, "हाँ जी, बोलिए।")
    c = ChainLLM([slow, fast])
    c.hedge_s = 0.05

    async def turn():
        slow.started = False
        return "".join([t async for t in c.stream([{"role": "user", "content": "hi"}])]), slow.started
    async def go():
        return [await turn() for _ in range(3)]
    results = asyncio.run(go())
    assert [r[1] for r in results] == [True, True, False]        # 3rd turn: no waiting for the slow model
    assert all(r[0].startswith("हाँ जी") for r in results)
