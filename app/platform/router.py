"""Session router: which call worker takes a new call, decided in the gateway in a few milliseconds.

No queue: a call has to be answered now or turned away (a caller will not wait in a queue for a worker), so the
router picks the least-loaded live worker from the registry, and if every worker is full the call is declined with
a clear "busy" message. Workers enforce their own capacity too, so two gateways racing for the last slot cannot
overfill one: the loser gets "busy" from the worker and the router tries the next.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time

from fastapi import WebSocket

from app.config import settings
from app.platform import agents, live

log = logging.getLogger("router")
BUSY = {"type": "error", "code": "busy", "message": "All lines are busy. Try again in a minute."}


async def resolve_start(start: dict) -> dict | None:
    """Browser start message -> the start message a worker runs: agent id, version and its full config."""
    aid = start.get("agent_id") or (start.get("scenario") if str(start.get("scenario") or "").startswith("agt_") else None)
    r = await agents.resolve(agent_id=aid, kind=start.get("mode"), legacy=start.get("scenario"), version=start.get("agent_version"))
    if r is None:
        return None
    a, v = r
    return {"type": "start", "agent_id": a.id, "agent_version": v.version, "business_id": a.business_id, "kind": a.kind,
            "config": v.config, "vary": bool(start.get("vary")), "source": start.get("source")}


# Calls this gateway sent to each worker in the last RECENT_S: the registry's load comes from heartbeats a few seconds
# old, so without this a burst of calls (all seeing the same "0 active") landed on ONE worker (found by the drill:
# 6 simultaneous calls, 6 on worker A, 0 on worker B).
RECENT_S = 6.0                                           # > the 5 s worker heartbeat
_recent: dict[str, list[float]] = {}


def _routed(url: str) -> int:
    now = time.monotonic()
    ts = [t for t in _recent.get(url, []) if now - t < RECENT_S]
    _recent[url] = ts
    return len(ts)


async def candidates() -> list[dict]:
    ws = [w for w in await live.workers() if not w.get("draining") and w.get("url")]
    load = lambda w: w.get("active", 0) + w.get("reserved", 0) + _routed(w["url"])
    ws = [w for w in ws if load(w) < w.get("capacity", 0)]
    random.shuffle(ws)                                   # equal load: spread, not always the first registered
    return sorted(ws, key=lambda w: load(w) / max(1, w.get("capacity", 1)))


async def route_browser_call(ws: WebSocket, start: dict, local_worker=None, business_id: str | None = None):
    """Runs a browser call to completion: on the in-process worker (ROLE=all) or proxied to a remote one."""
    msg = await resolve_start(start)
    if msg is not None and business_id and msg.get("business_id") != business_id:
        msg = None                                       # another business's agent: as if it did not exist
    if msg is None:
        await ws.send_text(json.dumps({"type": "error", "code": "unknown_agent", "message": "That agent does not exist."}))
        await ws.close(code=4404)
        return
    if local_worker is not None:
        if local_worker.try_reserve():
            return await local_worker.serve_browser(ws, msg, reserved=True)
        await ws.send_text(json.dumps(BUSY))
        await ws.close(code=1013)
        return
    for w in await candidates():
        _recent.setdefault(w["url"], []).append(time.monotonic())
        if await _proxy(ws, w, msg):
            return
    log.warning("no call worker with room: call declined")
    await ws.send_text(json.dumps(BUSY))
    await ws.close(code=1013)


async def _proxy(ws: WebSocket, w: dict, msg: dict) -> bool:
    """Media gateway: relays the browser's socket to the worker's. False = that worker turned the call away."""
    import websockets
    headers = {"x-internal-token": settings.internal_token} if settings.internal_token else {}
    try:
        up = await websockets.connect(w["url"].rstrip("/") + "/internal/call", additional_headers=headers,
                                      max_size=None, open_timeout=3, ping_interval=20)
    except Exception as e:
        log.warning("worker %s unreachable: %s", w.get("id"), e)
        return False
    try:
        await up.send(json.dumps(msg))
        first = await asyncio.wait_for(up.recv(), 15)
        if isinstance(first, str) and json.loads(first).get("code") == "busy":
            return False
        await (ws.send_text(first) if isinstance(first, str) else ws.send_bytes(first))

        async def down():
            async for m in up:
                await (ws.send_text(m) if isinstance(m, str) else ws.send_bytes(m))

        async def upstream():
            while True:
                m = await ws.receive()
                if m.get("type") == "websocket.disconnect":
                    return
                if m.get("bytes") is not None:
                    await up.send(m["bytes"])
                elif m.get("text") is not None:
                    await up.send(m["text"])

        t_down, t_up = asyncio.create_task(down()), asyncio.create_task(upstream())
        done, _ = await asyncio.wait({t_down, t_up}, return_when=asyncio.FIRST_COMPLETED)
        if t_up in done:            # the browser left: tell the worker, let it finish and save the call
            try:
                await up.close()
            except Exception:
                pass
        await asyncio.gather(t_down, return_exceptions=True)
        t_up.cancel()
        try:
            await ws.close()
        except Exception:
            pass
        return True
    finally:                        # a "busy" refusal only releases the worker; the browser tries the next one
        try:
            await up.close()
        except Exception:
            pass
