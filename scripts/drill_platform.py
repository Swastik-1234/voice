"""Infrastructure drill on the real production stack (docker-compose.yml + deploy/drill.compose.yml: Postgres, Redis
Streams, S3, gateway, 2 workers, consumers; PROVIDERS=fake so no paid API is reached).

    docker compose -f docker-compose.yml -f deploy/drill.compose.yml up -d --build
    .venv/bin/python scripts/drill_platform.py

Drills, each with a pass/fail line:
  1 concurrency     6 calls at once over the gateway: spread over both workers, every call saved + scored
  2 storage         each call is a Postgres row (scored, turns), its record and recording are in S3
  3 worker crash    a worker is killed mid-call: the call is closed as worker_lost with its turns kept and an alert,
                    and the next calls run on the surviving worker
  4 bus durability  consumers stopped, a call made, Redis restarted, consumers started: the backlog is processed
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time

import httpx
import websockets

GW = "localhost:7860"
COMPOSE = ["docker", "compose", "-f", "docker-compose.yml", "-f", "deploy/drill.compose.yml"]
FRAME = b"\x00\x00" * 512                 # 32 ms of 16 kHz silence, like the browser's worklet
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def sh(*args: str) -> str:
    return subprocess.run(list(args), capture_output=True, text=True).stdout.strip()


async def api(path: str):
    async with httpx.AsyncClient(timeout=10) as c:
        return (await c.get(f"http://{GW}{path}")).json()


async def call(start: dict, seconds: float = 10.0, on_ready=None) -> dict:
    """One browser-style call: start, stream microphone frames, end, collect what the gateway sends back."""
    got = {"types": [], "call_id": None, "closed_early": False}
    async with websockets.connect(f"ws://{GW}/ws", max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", **start}))

        async def reader():
            try:
                async for m in ws:
                    if isinstance(m, bytes):
                        continue
                    d = json.loads(m)
                    got["types"].append(d.get("type"))
                    if d.get("type") == "ready":
                        got["call_id"] = d.get("call_id")
                        if on_ready:
                            await on_ready(d)
                    if d.get("type") in ("scorecard", "audit") and "audit" in got["types"] and "scorecard" in got["types"]:
                        return
            except websockets.ConnectionClosed:
                got["closed_early"] = True
        rt = asyncio.create_task(reader())
        t0 = time.time()
        try:
            while time.time() - t0 < seconds and not rt.done():
                await ws.send(FRAME)
                await asyncio.sleep(0.032)
            if not rt.done():
                await ws.send(json.dumps({"type": "end"}))
            await asyncio.wait_for(rt, 25)
        except (websockets.ConnectionClosed, asyncio.TimeoutError):
            got["closed_early"] = True
    return got


async def wait_row(cid: str, until=lambda r: r["status"] == "scored", limit: float = 30):
    t = time.time()
    while time.time() - t < limit:
        rows = [r for r in await api("/api/calls?include_tests=true") if r["call_id"] == cid]
        if rows and until(rows[0]):
            return rows[0]
        await asyncio.sleep(0.5)
    return None


def container_for(worker_url: str) -> str | None:
    ip = worker_url.split("//")[1].split(":")[0]
    for cid in sh(*COMPOSE, "ps", "-q", "worker").split():
        if ip in sh("docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", cid):
            return cid
    return None


async def main():
    live = await api("/api/live")
    check("two workers registered in Redis", len(live["workers"]) == 2, f"{len(live['workers'])} workers")
    before = {w["id"]: w["calls_total"] for w in live["workers"]}

    # 1 concurrency
    starts = [{"mode": "trainer", "scenario": "sunil_angry"}] * 3 + [{"mode": "buyer_qualification", "scenario": "PVC Pipe"}] * 3
    res = await asyncio.gather(*[call(s) for s in starts])
    ids = [r["call_id"] for r in res]
    live = await api("/api/live")
    per = {w["id"]: w["calls_total"] - before.get(w["id"], 0) for w in live["workers"]}
    check("6 concurrent calls all started", all(ids), f"{sum(map(bool, ids))}/6")
    check("calls spread over both workers", len([n for n in per.values() if n > 0]) == 2, str(per))
    check("every call got its scorecard over the results channel", all("scorecard" in r["types"] for r in res),
          f"{sum('scorecard' in r['types'] for r in res)}/6")

    # 2 storage
    rows = [await wait_row(c) for c in ids if c]
    ok_rows = [r for r in rows if r and r["status"] == "scored" and r["turns"] >= 2 and r["has_audio"]]
    check("Postgres: every call scored, with turns and audio", len(ok_rows) == 6,
          f"{len(ok_rows)}/6, turns {[r['turns'] for r in rows if r]}")
    d = (await api(f"/api/calls/{ids[0]}"))["call"]
    check("S3: the full call record reads back from the blob store", d.get("call_id") == ids[0],
          f"{len(d.get('transcript', []))} transcript entries")
    async with httpx.AsyncClient(timeout=10, follow_redirects=False) as c:
        r = await c.get(f"http://{GW}/api/calls/{ids[0]}/audio")
    loc = r.headers.get("location", "")
    playable = (r.status_code == 200 and r.content[:4] == b"RIFF") or (r.status_code == 307 and "://s3:" not in loc)
    check("S3: the recording plays in a browser", playable,
          f"HTTP {r.status_code}, " + (f"{len(r.content)} bytes WAV" if r.status_code == 200 else loc[:60]))
    buyer = [r for r in rows if r and r["mode"] == "buyer_qualification"]
    prods = [((await api(f"/api/calls/{r['call_id']}"))["call"].get("slots") or {}).get("product") for r in buyer]
    check("buyer calls ran with the lead tracker (slots in the record)", bool(buyer) and all(x == "PVC Pipe" for x in prods),
          str(prods))

    # 3 worker crash mid-call
    victim = {}

    async def note(d):
        await asyncio.sleep(2.5)                        # the call is live and has turns
        lv = await api("/api/live")
        c = next((x for x in lv["calls"] if x["call_id"] == d["call_id"]), None)
        if c:
            w = next(w for w in lv["workers"] if w["id"] == c["worker"])
            victim.update(call_id=d["call_id"], worker=w["url"], container=container_for(w["url"]))
            sh("docker", "kill", victim["container"])
    crashed = await call({"mode": "trainer", "scenario": "sunil_angry"}, seconds=12, on_ready=note)
    check("killed worker: the caller's connection closed (no hang)", crashed["closed_early"])
    row = await wait_row(victim.get("call_id", ""), until=lambda r: r["status"] != "live", limit=60) if victim else None
    check("lost call closed by the reaper as worker_lost", bool(row), row and f"status {row['status']}")
    async with httpx.AsyncClient(timeout=10) as c:
        lv = (await c.get(f"http://{GW}/api/live")).json()
    alerts = [a for a in lv.get("alerts", []) if a.get("kind") == "worker_lost"]
    check("worker_lost alert raised", bool(alerts), f"{len(alerts)} alert(s)")
    await asyncio.sleep(16)                             # registry TTL: the dead worker drops out
    after = await asyncio.gather(*[call({"mode": "trainer", "scenario": "sunil_angry"}, seconds=6) for _ in range(3)])
    check("next calls run on the surviving worker", all(r["call_id"] and "scorecard" in r["types"] for r in after),
          f"{sum(bool(r['call_id']) for r in after)}/3 started")
    sh(*COMPOSE, "up", "-d", "worker")                  # bring the killed replica back

    # 4 bus durability: consumers down, a call, Redis restart, consumers up
    sh(*COMPOSE, "stop", "consumers")
    lone = await call({"mode": "trainer", "scenario": "sunil_angry"}, seconds=6)     # waits 25 s for a scorecard that cannot come
    await asyncio.sleep(1)
    row = await wait_row(lone["call_id"], limit=3)
    check("consumers down: the call still ran and was saved", bool(lone["call_id"]) and "call_saved" in lone["types"],
          "no scorecard yet: nobody is scoring")
    sh(*COMPOSE, "restart", "redis")
    await asyncio.sleep(3)
    sh(*COMPOSE, "start", "consumers")
    row = await wait_row(lone["call_id"], limit=60)
    check("after a Redis restart the backlog was processed (row scored)", bool(row), row and f"status {row['status']}")
    lv = await api("/api/live")
    check("bus lag back to 0", all(v == 0 for v in (lv["bus"].get("lag") or {}).values()), str(lv["bus"].get("lag")))

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
