"""LLM access for every role in the system, via OpenAI-compatible endpoints.

Each ROLE (talker, state tracker, judge, gym caller) is configured as a chain of "provider:model"
specs, e.g. "sarvam:sarvam-105b-conversations,groq:openai/gpt-oss-20b". The chain gives:
  - rate-limit resilience: a 429 / outage on one provider falls through to the next
  - truncation resilience: a reply that stops after 2 tokens ("Nam" + stop) is retried
  - A/B by config: swap the talker for our fine-tuned local model ("ollama:asha-sft") in one line
Providers: Sarvam (Indic-first, India-hosted), Groq (LPU, very low latency), Ollama/vLLM (local / self-hosted).
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import AsyncIterator, Awaitable, Callable

import asyncio
from contextlib import aclosing

import httpx
from openai import AsyncOpenAI

from app.config import settings
from app.providers.base import LLM

log = logging.getLogger("llm")


# The SDK default timeout is 600 s: one stalled connection would freeze a live call. Fail fast instead and
# let the fallback chain take over.
TIMEOUT = httpx.Timeout(20.0, connect=5.0)


def make_client(provider: str, max_retries: int = 2) -> AsyncOpenAI:
    if provider == "groq":
        # the SDK honours retry-after on 429s; batch jobs pass a higher max_retries
        return AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=settings.groq_api_key,
                           max_retries=max_retries, timeout=TIMEOUT)
    if provider == "sarvam":
        return AsyncOpenAI(base_url="https://api.sarvam.ai/v1", api_key=settings.sarvam_api_key,
                           max_retries=max_retries, default_headers={"api-subscription-key": settings.sarvam_api_key}, timeout=TIMEOUT)
    if provider == "ollama":
        return AsyncOpenAI(base_url=settings.ollama_base_url, api_key="ollama", max_retries=max_retries, timeout=TIMEOUT)
    if provider == "mlx":
        return AsyncOpenAI(base_url=settings.mlx_base_url, api_key="mlx", max_retries=max_retries, timeout=TIMEOUT)
    if provider == "vllm":
        return AsyncOpenAI(base_url=settings.vllm_base_url, api_key="vllm", max_retries=max_retries, timeout=TIMEOUT)
    raise ValueError(f"unknown llm provider {provider}")


def extra_for(provider: str, model: str, reasoning: str | None = None) -> dict | None:
    """Provider-specific knobs. In the voice path reasoning is OFF (thinking tokens = latency);
    background jobs (state, judge) may ask for a little reasoning."""
    if provider == "groq":
        if "gpt-oss" in model:
            return {"reasoning_effort": reasoning or "low", "include_reasoning": False}
        if "qwen3" in model:
            return {"reasoning_effort": "none"}
    if provider == "sarvam":
        return {"reasoning_effort": reasoning}          # None disables thinking
    return None


class RateLimiter:
    """Client-side pacing (per process, per provider). Staying under a provider's requests/minute limit is
    much cheaper than hitting 429s and cascading into fallbacks whose quotas may also be spent."""
    _limiters: dict[str, "RateLimiter"] = {}

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm
        self.next_at = 0.0
        self.lock = asyncio.Lock()

    @classmethod
    def for_provider(cls, provider: str) -> "RateLimiter | None":
        rpm = {"sarvam": settings.sarvam_rpm}.get(provider)
        if not rpm:
            return None
        if provider not in cls._limiters:
            cls._limiters[provider] = cls(rpm)
        return cls._limiters[provider]

    async def wait(self, urgent: bool = False):
        """urgent (a caller is waiting for this reply): go now and push background work back instead. Measured on a
        practice call: with the mood tracker on the same provider, voice replies queued up to 1.7 s behind it."""
        async with self.lock:
            now = time.monotonic()
            delay = 0.0 if urgent else self.next_at - now
            self.next_at = max(now, self.next_at) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


LOCAL_PROVIDERS = ("mlx", "ollama", "vllm")       # our own models (fine-tuned student), served by us


class OpenAICompatLLM(LLM):
    """One provider + one model."""

    def __init__(self, provider: str, model: str, max_retries: int = 2):
        self.provider, self.model = provider, model
        self.client = make_client(provider, max_retries)
        self.name = f"{provider}:{model}"
        self.limiter = RateLimiter.for_provider(provider)

    async def _pace(self, urgent: bool = False):
        if self.limiter:
            await self.limiter.wait(urgent)

    async def complete(self, messages, temperature: float = 0.7, max_tokens: int = 300, reasoning: str | None = None,
                       timeout: float = 30.0) -> str:
        await self._pace()
        resp = await self.client.with_options(timeout=timeout).chat.completions.create(
            model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens,
            extra_body=extra_for(self.provider, self.model, reasoning))
        ch = resp.choices[0]
        if ch.finish_reason == "length" and not (ch.message.content or "").strip():
            # reasoning tokens ate the whole budget: retry once without reasoning and a bigger budget
            resp = await self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens * 2,
                extra_body=extra_for(self.provider, self.model, None))
            ch = resp.choices[0]
        return ch.message.content or ""

    async def stream(self, messages, temperature: float = 0.6, max_tokens: int = 220,
                     first_token_timeout: float = 8.0) -> AsyncIterator[str]:
        if self.provider in LOCAL_PROVIDERS and any(m["role"] == "system" for m in messages[1:]):
            # our fine-tuned student was trained on the student format (hint folded into the caller's turn); when it
            # answers as a FALLBACK the session built the cloud format, so convert here
            from app.agent.state import to_student_messages
            messages = to_student_messages(messages)
        await self._pace(urgent=True)          # streaming = a live voice turn
        if "gpt-oss" in self.model:
            # gpt-oss always reasons (hidden), and those tokens count against max_tokens: with 220 the whole budget
            # went on thinking and the reply was EMPTY (gym, 2026-12-05: 61 of 189 turns). Room for the reasoning,
            # the spoken reply is still capped by the session's own sentence/word limits.
            max_tokens += 600
        resp = await asyncio.wait_for(self.client.chat.completions.create(
            model=self.model, messages=messages, stream=True, temperature=temperature, max_tokens=max_tokens,
            extra_body=extra_for(self.provider, self.model)), first_token_timeout)
        it = resp.__aiter__()
        first = True
        try:
            while True:
                try:   # a stream that goes silent mid-reply is treated as a failure, not waited on forever
                    chunk = await asyncio.wait_for(it.__anext__(), first_token_timeout if first else 10.0)
                except StopAsyncIteration:
                    return
                if chunk.choices and chunk.choices[0].delta.content:
                    first = False
                    yield chunk.choices[0].delta.content
        finally:
            # barge-in, a reply cap, a guard or a lost race: close the HTTP stream NOW, so the provider stops
            # generating (and billing) the rest of a reply nobody will hear. Without this the connection stayed
            # open until garbage collection.
            await resp.close()

    async def complete_json(self, messages, temperature: float = 0.0, max_tokens: int = 1500,
                            reasoning: str | None = "low", timeout: float = 120.0) -> dict:
        """Long structured outputs (judge scorecards: ~1-2k tokens) legitimately take 20-40 s."""
        """JSON output. Reasoning tokens count against max_tokens, so budget generously; if strict JSON mode
        fails validation, retry once without it and parse leniently."""
        extra = extra_for(self.provider, self.model, reasoning)
        await self._pace()
        client = self.client.with_options(timeout=timeout)
        try:
            resp = await client.chat.completions.create(
                model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                response_format={"type": "json_object"}, extra_body=extra)
        except Exception as e:
            if "json" not in str(e).lower():
                raise
            resp = await client.chat.completions.create(
                model=self.model, messages=messages + [{"role": "user", "content": "Reply with ONLY the JSON object."}],
                temperature=temperature, max_tokens=max_tokens, extra_body=extra)
        out = parse_json(resp.choices[0].message.content or "{}")
        if not out and resp.choices[0].finish_reason == "length":
            # truncated JSON (reasoning + long output > budget): retry with double budget, no reasoning
            resp = await client.chat.completions.create(
                model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens * 2,
                response_format={"type": "json_object"}, extra_body=extra_for(self.provider, self.model, None))
            out = parse_json(resp.choices[0].message.content or "{}")
        return out


class ChainLLM(LLM):
    """Ordered fallback chain of OpenAICompatLLM. `on_fallback(detail)` lets the caller log/emit events."""

    # circuit breaker: a member that returned 429 is skipped until its cooldown expires
    _cooldown_until: dict[str, float] = {}

    def __init__(self, members: list[OpenAICompatLLM], on_fallback: Callable[[str], Awaitable[None]] | None = None):
        self.members = members
        self.on_fallback = on_fallback
        self.last_used: str | None = None
        self.hedge_losses: dict[str, int] = {}   # consecutive races a member lost (this call)
        self.skip_turns: dict[str, int] = {}     # member -> turns to skip it (too slow to ever win)

    def _available(self) -> list[OpenAICompatLLM]:
        now = time.time()
        live = [m for m in self.members if ChainLLM._cooldown_until.get(m.name, 0) <= now]
        fast = [m for m in live if not self.skip_turns.get(m.name)]
        return fast or live or self.members[-1:]

    def _race_result(self, first: OpenAICompatLLM, won: bool):
        """A member that loses the first-token race twice in a row is skipped for the next 4 turns: waiting
        hedge_s for it every turn only adds latency (a live call paid +0.9 s on all 15 turns)."""
        for name in list(self.skip_turns):
            self.skip_turns[name] -= 1
            if self.skip_turns[name] <= 0:
                del self.skip_turns[name]
        if won:
            self.hedge_losses[first.name] = 0
            return
        self.hedge_losses[first.name] = self.hedge_losses.get(first.name, 0) + 1
        if self.hedge_losses[first.name] >= 2:
            self.skip_turns[first.name], self.hedge_losses[first.name] = 4, 0

    @staticmethod
    def _trip(m: OpenAICompatLLM, err: str):
        try:
            from app.platform.health import classify, report
            if classify(err) != "failing":                     # credit / key / rate problems: alert the operator
                report(m.name, err)
        except Exception:
            pass
        if "402" in err or "no credits" in err.lower() or "insufficient_quota" in err:
            ChainLLM._cooldown_until[m.name] = time.time() + 3600      # out of credit: stop trying for an hour
            return
        if "429" in err or "rate limit" in err.lower():
            daily = "per day" in err.lower() or "TPD" in err or "RPD" in err
            ChainLLM._cooldown_until[m.name] = time.time() + (1800 if daily else 30)

    @property
    def name(self) -> str:
        return " > ".join(m.name for m in self.members)

    @property
    def model(self) -> str:
        return self.members[0].model

    async def _fell_back(self, m: OpenAICompatLLM, reason: str):
        log.warning("llm fallback from %s: %s", m.name, reason)
        if self.on_fallback:
            await self.on_fallback(f"{m.name}: {reason}")

    hedge_s: float | None = None     # voice talker: start the next member if the first gives no text by then

    async def stream(self, messages, **kw) -> AsyncIterator[str]:
        """The first ~15 chars are buffered so a truncated reply ("Bha" + stop) is never spoken; on an error
        or truncation BEFORE anything was released, the next member is tried."""
        members = self._available()
        if self.hedge_s and len(members) > 1:
            async with aclosing(self._hedged(members, messages, **kw)) as g:
                async for tok in g:
                    yield tok
            return
        for i, m in enumerate(members):
            last = i == len(members) - 1
            buf, released = "", False
            try:
                async with aclosing(m.stream(messages, **kw)) as g:     # an early exit closes the member's stream
                    async for tok in g:
                        if released:
                            yield tok
                            continue
                        buf += tok
                        if len(buf) >= 15 or re.search(r"[.!?।]", buf):
                            released = True
                            self.last_used = m.name
                            yield buf
                if released:
                    return
                if buf.strip() and (re.search(r"[.!?।\]]\s*$", buf.strip()) or last):
                    self.last_used = m.name
                    yield buf                       # short but complete ("Ji?"), or nothing better left
                    return
                reason = f"truncated reply {buf!r}"
            except Exception as e:
                if released:
                    raise
                reason = str(e)[:300]
                self._trip(m, reason)
            if not last:
                await self._fell_back(m, reason[:160])

    async def _hedged(self, members, messages, **kw) -> AsyncIterator[str]:
        """Race for the first words: live first-token p99 was 1.3 s and a stalled stream waited up to 8 s before
        falling back. If the first member has released nothing after hedge_s, the second starts in parallel;
        whichever releases ~15 chars first is spoken and the other is cancelled. Errors still fall through."""
        q: asyncio.Queue = asyncio.Queue()
        tasks: dict[int, asyncio.Task] = {}
        bufs = {0: "", 1: ""}
        ended: set[int] = set()

        async def pump(i):
            try:
                async with aclosing(members[i].stream(messages, **kw)) as g:   # the race's loser is closed, not leaked
                    async for tok in g:
                        await q.put((i, tok))
                await q.put((i, None))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                await q.put((i, e))

        def start(i):
            if i not in tasks and i < len(members):
                tasks[i] = asyncio.create_task(pump(i))

        start(0)
        deadline = asyncio.get_running_loop().time() + self.hedge_s
        winner = None
        try:
            while True:
                wait = None if (winner is not None or 1 in tasks) else max(0.0, deadline - asyncio.get_running_loop().time())
                try:
                    i, tok = await asyncio.wait_for(q.get(), wait)
                except asyncio.TimeoutError:
                    await self._fell_back(members[0], f"no text after {self.hedge_s:.1f} s: hedging")
                    start(1)
                    continue
                if winner is not None and i != winner:
                    continue
                if isinstance(tok, Exception) or tok is None:
                    if isinstance(tok, Exception):
                        self._trip(members[i], str(tok)[:300])
                    if winner == i:
                        if isinstance(tok, Exception):
                            raise tok
                        return
                    if tok is None and bufs[i].strip():          # short but complete ("जी?")
                        self.last_used = members[i].name
                        yield bufs[i]
                        return
                    ended.add(i)
                    if i == 0:
                        start(1)
                    if ended >= set(range(min(2, len(members)))):
                        rest = members[2:]
                        if not rest:
                            raise RuntimeError("all LLMs failed")
                        async with aclosing(ChainLLM(rest).stream(messages, **kw)) as g:
                            async for t in g:
                                yield t
                        return
                    continue
                if winner is None:
                    bufs[i] += tok
                    if len(bufs[i]) >= 15 or re.search(r"[.!?।]", bufs[i]):
                        winner = i
                        self.last_used = members[i].name
                        self._race_result(members[0], won=i == 0)
                        for j, t in tasks.items():
                            if j != i:
                                t.cancel()
                        yield bufs[i]
                else:
                    yield tok
        finally:
            for t in tasks.values():
                t.cancel()

    async def _first_ok(self, fn_name: str, messages, **kw):
        err = None
        members = self._available()
        for i, m in enumerate(members):
            try:
                out = await getattr(m, fn_name)(messages, **kw)
                if out or i == len(members) - 1:
                    self.last_used = m.name
                    return out
                err = "empty output"
            except Exception as e:
                err = str(e)[:300]
                self._trip(m, err)
            if i < len(members) - 1:
                await self._fell_back(m, err[:160])
        raise RuntimeError(f"all LLMs failed: {err}")

    async def complete(self, messages, **kw) -> str:
        return await self._first_ok("complete", messages, **kw)

    async def complete_json(self, messages, **kw) -> dict:
        return await self._first_ok("complete_json", messages, **kw)


def parse_spec(spec: str) -> list[tuple[str, str]]:
    """'sarvam:sarvam-105b,groq:openai/gpt-oss-20b' -> [('sarvam','sarvam-105b'), ('groq','openai/gpt-oss-20b')]"""
    out = []
    for part in spec.split(","):
        provider, _, model = part.strip().partition(":")
        out.append((provider, model))
    return out


def chain(spec: str, max_retries: int = 1, on_fallback=None) -> ChainLLM:
    """Only the LAST member retries (SDK backoff honours retry-after); earlier members fail fast so the
    chain moves on immediately instead of sleeping on a rate-limited provider."""
    usable = [(p, m) for p, m in parse_spec(spec)
              if {"groq": settings.groq_api_key, "sarvam": settings.sarvam_api_key}.get(p, "local")]
    members = [OpenAICompatLLM(p, m, max_retries if i == len(usable) - 1 else 0) for i, (p, m) in enumerate(usable)]
    if not members:
        raise RuntimeError(f"no usable provider in {spec!r}")
    return ChainLLM(members, on_fallback)


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            return {}
