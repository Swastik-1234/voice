"""Event bus between the call path and everything that can be eventually consistent.

A call worker only publishes ("call.started", "call.turn", "call.ended", ...) and never waits on a database, the
scorer or analytics. Consumers read the stream in named groups, each at its own pace, and acknowledge an event only
after handling it, so a crash mid-event means a redelivery, not a lost row.

  REDIS_URL set -> Redis Streams (XADD / XREADGROUP / XACK); several processes, several consumers per group
  unset         -> InProcessBus: the same semantics inside one process (local default, tests)

Per-call results (the scorecard and audit going back to the caller's browser) use a short-lived per-call stream.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from typing import Awaitable, Callable

from app.config import settings

log = logging.getLogger("bus")
CALLS = "calls"                        # the one ordered stream of call lifecycle events
DEAD = "calls.dead"                    # events a consumer failed on 3 times (kept for inspection)
Handler = Callable[[dict], Awaitable[None]]
RETRY_BASE_S = 0.2                     # backoff between the 3 attempts a consumer gets per event


async def _handle_with_retry(handler: Handler, ev: dict, group: str) -> bool:
    for attempt in range(3):
        try:
            await handler(ev)
            return True
        except Exception as e:
            log.warning("consumer %s failed on %s (attempt %d): %s", group, ev.get("type"), attempt + 1, str(e)[:200])
            await asyncio.sleep(RETRY_BASE_S * 2 ** attempt)
    return False


class InProcessBus:
    def __init__(self):
        self.events: dict[str, list[dict]] = defaultdict(list)
        self.base: dict[str, int] = defaultdict(int)           # index of events[stream][0] (after trimming)
        self.offsets: dict[tuple[str, str], int] = {}
        self.cond = asyncio.Condition()
        self.results: dict[str, list[dict]] = defaultdict(list)
        self.result_cond = asyncio.Condition()
        self.published = 0

    async def publish(self, stream: str, event: dict):
        event = {**event, "ts": event.get("ts") or time.time()}
        async with self.cond:
            self.events[stream].append(event)
            self.published += 1
            self.cond.notify_all()

    async def consume(self, stream: str, group: str, consumer: str, handler: Handler, stop: asyncio.Event | None = None):
        """Consumers in one group share its offset (each event goes to one of them), like a Redis consumer group."""
        key = (stream, group)
        self.offsets.setdefault(key, self.base[stream])
        while not (stop and stop.is_set()):
            async with self.cond:
                while self.offsets[key] >= self.base[stream] + len(self.events[stream]):
                    try:
                        await asyncio.wait_for(self.cond.wait(), 1.0)
                    except asyncio.TimeoutError:
                        if stop and stop.is_set():
                            return
                ev = self.events[stream][self.offsets[key] - self.base[stream]]
                self.offsets[key] += 1
                self._trim(stream)
            if not await _handle_with_retry(handler, ev, group):
                await self.publish(DEAD, {"group": group, "event": ev})

    def _trim(self, stream: str):
        groups = [o for (s, _), o in self.offsets.items() if s == stream]
        done = min(groups) - self.base[stream] if groups else 0
        if done > 1000:
            del self.events[stream][:done]
            self.base[stream] += done

    async def lag(self, stream: str = CALLS) -> dict:
        end = self.base[stream] + len(self.events[stream])
        return {g: end - o for (s, g), o in self.offsets.items() if s == stream}

    async def publish_result(self, call_id: str, msg: dict):
        async with self.result_cond:
            self.results[call_id].append(msg)
            self.result_cond.notify_all()

    async def results_for(self, call_id: str, timeout_s: float):
        """Yields every result message for one call until the "done" one or the timeout."""
        i, deadline = 0, time.monotonic() + timeout_s
        try:
            while time.monotonic() < deadline:
                async with self.result_cond:
                    while i >= len(self.results[call_id]):
                        left = deadline - time.monotonic()
                        if left <= 0:
                            return
                        try:
                            await asyncio.wait_for(self.result_cond.wait(), left)
                        except asyncio.TimeoutError:
                            return
                    msg = self.results[call_id][i]
                i += 1
                yield msg
                if msg.get("type") == "done":
                    return
        finally:
            self.results.pop(call_id, None)

    async def close(self):
        pass


class RedisBus:
    def __init__(self, url: str):
        import redis.asyncio as aioredis
        self.r = aioredis.from_url(url, decode_responses=True)
        self.published = 0

    async def publish(self, stream: str, event: dict):
        event = {**event, "ts": event.get("ts") or time.time()}
        await self.r.xadd(stream, {"data": json.dumps(event, ensure_ascii=False)}, maxlen=200_000, approximate=True)
        self.published += 1

    async def consume(self, stream: str, group: str, consumer: str, handler: Handler, stop: asyncio.Event | None = None):
        try:
            await self.r.xgroup_create(stream, group, id="0", mkstream=True)
        except Exception as e:                       # BUSYGROUP: the group already exists
            if "BUSYGROUP" not in str(e):
                raise
        pending = True                   # first re-read this consumer's own unacknowledged events (a crash mid-handling)
        while not (stop and stop.is_set()):
            resp = await self.r.xreadgroup(group, consumer, {stream: "0" if pending else ">"}, count=50,
                                           block=None if pending else 1000)
            entries = resp[0][1] if resp else []
            if pending and not entries:
                pending = False
                continue
            for eid, fields in entries:
                ev = json.loads(fields["data"])
                if not await _handle_with_retry(handler, ev, group):
                    await self.publish(DEAD, {"group": group, "event": ev})
                await self.r.xack(stream, group, eid)

    async def lag(self, stream: str = CALLS) -> dict:
        try:
            return {g["name"]: g.get("lag") if g.get("lag") is not None else g.get("pending")
                    for g in await self.r.xinfo_groups(stream)}
        except Exception:
            return {}

    async def publish_result(self, call_id: str, msg: dict):
        k = f"results:{call_id}"
        await self.r.xadd(k, {"data": json.dumps(msg, ensure_ascii=False)}, maxlen=100)
        await self.r.expire(k, 3600)

    async def results_for(self, call_id: str, timeout_s: float):
        k, last, deadline = f"results:{call_id}", "0", time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            resp = await self.r.xread({k: last}, count=10, block=1000)
            for _, entries in resp or []:
                for eid, fields in entries:
                    last = eid
                    msg = json.loads(fields["data"])
                    yield msg
                    if msg.get("type") == "done":
                        return

    async def close(self):
        await self.r.aclose()


_bus = None


def bus():
    global _bus
    if _bus is None:
        _bus = RedisBus(settings.redis_url) if settings.redis_url else InProcessBus()
    return _bus


def set_bus(b):
    global _bus
    _bus = b
