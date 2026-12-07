"""A cancelled or cut-short reply must close the provider's HTTP stream at once: otherwise the model keeps
generating (and billing) a reply nobody will hear. Uses a real local OpenAI-compatible streaming server and the
real openai/httpx client, so the test sees what a provider sees: the connection dropping."""
import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

from app.providers.llm_openai import ChainLLM, OpenAICompatLLM

STATE = {"open": 0, "closed": [], "sent": 0}


async def completions(request):
    await request.json()

    async def gen():
        STATE["open"] += 1
        try:
            for i in range(400):                       # a long reply, one token every 20 ms
                d = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                     "choices": [{"index": 0, "delta": {"content": f"शब्द{i} "}, "finish_reason": None}]}
                yield f"data: {json.dumps(d, ensure_ascii=False)}\n\n"
                STATE["sent"] += 1
                await asyncio.sleep(0.02)
            yield "data: [DONE]\n\n"
        finally:
            STATE["open"] -= 1
            STATE["closed"].append(time.monotonic())
    return StreamingResponse(gen(), media_type="text/event-stream")


@pytest.fixture(scope="module")
def server():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    app = Starlette(routes=[Route("/v1/chat/completions", completions, methods=["POST"])])
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/v1"
    srv.should_exit = True
    th.join(5)


def _llm(url):
    """The production provider class, pointed at the local server (no API keys involved)."""
    from openai import AsyncOpenAI
    m = OpenAICompatLLM.__new__(OpenAICompatLLM)
    m.provider, m.model, m.name, m.limiter = "test", "m", "test:m", None
    m.client = AsyncOpenAI(base_url=url, api_key="k", max_retries=0)
    return m


async def _wait_closed(n: int, timeout: float = 2.0) -> float | None:
    t = time.monotonic()
    while time.monotonic() - t < timeout:
        if len(STATE["closed"]) >= n and STATE["open"] == 0:
            return STATE["closed"][-1]
        await asyncio.sleep(0.01)
    return None


def test_breaking_out_of_a_reply_closes_the_provider_stream(server):
    async def run():
        n = len(STATE["closed"])
        llm = ChainLLM([_llm(server)])
        got = []
        from contextlib import aclosing
        async with aclosing(llm.stream([{"role": "user", "content": "hi"}])) as g:
            async for tok in g:
                got.append(tok)
                if len(got) >= 5:
                    break                                    # the reply cap / a guard: stop reading
        t_break = time.monotonic()
        closed = await _wait_closed(n + 1)
        assert closed is not None, "the provider's stream stayed open after the reply was cut short"
        assert closed - t_break < 0.3
        sent_after = STATE["sent"]
        await asyncio.sleep(0.3)
        assert STATE["sent"] == sent_after                  # the server stopped producing tokens
    asyncio.run(run())


def test_cancelling_the_reply_task_closes_the_provider_stream(server):
    async def run():
        n = len(STATE["closed"])
        llm = ChainLLM([_llm(server)])

        async def reply():
            async for _ in llm.stream([{"role": "user", "content": "hi"}]):
                pass
        task = asyncio.create_task(reply())
        await asyncio.sleep(0.4)                             # ~a dozen tokens in: the caller barges in
        task.cancel()
        t_cancel = time.monotonic()
        with pytest.raises(asyncio.CancelledError):
            await task
        closed = await _wait_closed(n + 1)
        assert closed is not None and closed - t_cancel < 0.3
    asyncio.run(run())


def test_the_hedged_race_loser_is_closed(server):
    async def run():
        n = len(STATE["closed"])
        slow = _llm(server)
        orig = slow.stream

        async def slow_start(messages, **kw):                # the first model stalls past the hedge window
            await asyncio.sleep(0.5)
            async for t in orig(messages, **kw):
                yield t
        slow.stream = slow_start
        fast = _llm(server)
        llm = ChainLLM([slow, fast])
        llm.hedge_s = 0.1
        out = ""
        from contextlib import aclosing
        async with aclosing(llm.stream([{"role": "user", "content": "hi"}])) as g:
            async for tok in g:
                out += tok
                if len(out) > 60:
                    break
        assert await _wait_closed(n + 1, 3.0) is not None
        await asyncio.sleep(0.8)                              # the stalled one has started by now: must be closed too
        assert STATE["open"] == 0, f"{STATE['open']} provider stream(s) leaked by the race"
    asyncio.run(run())
