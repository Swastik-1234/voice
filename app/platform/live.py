"""Short-lived shared state: which call workers are up (and how full), and which calls are live right now.

Everything here expires on its own (TTL), so a worker that dies simply disappears from the registry and its calls
drop off the live board without anyone cleaning up. Redis when REDIS_URL is set, a process-local dict otherwise.
"""
from __future__ import annotations

import json
import time

from app.config import settings

WORKER_TTL_S = 15
CALL_TTL_S = 30


class LocalLive:
    def __init__(self):
        self.d: dict[str, tuple[float, dict]] = {}

    async def put(self, key: str, value: dict, ttl_s: float):
        self.d[key] = (time.time() + ttl_s, value)

    async def delete(self, key: str):
        self.d.pop(key, None)

    async def scan(self, prefix: str) -> list[dict]:
        t = time.time()
        for k in [k for k, (exp, _) in self.d.items() if exp < t]:
            self.d.pop(k, None)
        return [v for k, (_, v) in self.d.items() if k.startswith(prefix)]


class RedisLive:
    def __init__(self, url: str):
        import redis.asyncio as aioredis
        self.r = aioredis.from_url(url, decode_responses=True)

    async def put(self, key: str, value: dict, ttl_s: float):
        await self.r.set(key, json.dumps(value, ensure_ascii=False), ex=max(1, int(ttl_s)))

    async def delete(self, key: str):
        await self.r.delete(key)

    async def scan(self, prefix: str) -> list[dict]:
        keys = [k async for k in self.r.scan_iter(match=prefix + "*", count=500)]
        vals = await self.r.mget(keys) if keys else []
        return [json.loads(v) for v in vals if v]


_live = None


def live():
    global _live
    if _live is None:
        _live = RedisLive(settings.redis_url) if settings.redis_url else LocalLive()
    return _live


def set_live(x):
    global _live
    _live = x


async def heartbeat_worker(info: dict):
    await live().put(f"worker:{info['id']}", {**info, "seen": time.time()}, WORKER_TTL_S)


async def workers() -> list[dict]:
    return sorted(await live().scan("worker:"), key=lambda w: w["id"])


async def put_call(call: dict):
    await live().put(f"live:{call['call_id']}", {**call, "seen": time.time()}, CALL_TTL_S)


async def drop_call(call_id: str):
    await live().delete(f"live:{call_id}")


async def live_calls() -> list[dict]:
    return sorted(await live().scan("live:"), key=lambda c: c.get("started_at", 0))
