"""Bus consumers: everything that used to run inside the call path, now eventually consistent.

  db        call.* events -> calls / call_turns / scorecards rows (idempotent: a redelivered event is a no-op)
  postcall  call.ended    -> LLM-judge scorecard + second-model audit; results also go back to the caller's browser
  alerts    call.*        -> alert rows for slow turns, model fallbacks, errors, abuse, silent calls

Each runs as its own consumer group, so a slow scorer never delays the transcript rows and vice versa.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile

from sqlalchemy import delete, select

from app.analysis.compliance import redact
from app.config import settings
from app.platform import db
from app.platform.blobs import blobs, score_key
from app.platform.bus import CALLS, bus
from app.platform.summary import columns

log = logging.getLogger("consumers")
SLOW_TURN_MS = int(os.getenv("ALERT_SLOW_TURN_MS", "2500"))


# ------------------------------------------------------------------ db writer
async def _turn(s, call_id: str, seq: int) -> db.CallTurn | None:
    return (await s.execute(select(db.CallTurn).where(db.CallTurn.call_id == call_id, db.CallTurn.seq == seq))).scalar_one_or_none()


async def db_writer(ev: dict):
    t, cid = ev.get("type"), ev.get("call_id")
    if not cid:
        return
    async with db.session() as s:
        call = await s.get(db.Call, cid)
        if t == "call.started":
            if call is None:
                call = db.Call(id=cid)
                s.add(call)
            for k in ("business_id", "agent_id", "agent_version", "mode", "title", "who", "industry", "source", "channel",
                      "worker_id", "started_at", "experiment", "providers"):
                if ev.get(k) is not None:
                    setattr(call, k, ev[k])
            call.status = "live"
        elif call is None:
            log.warning("%s for unknown call %s (started event missing?)", t, cid)
            if t != "call.ended":
                return
            call = db.Call(id=cid, mode=ev.get("mode") or "")
            s.add(call)
        if t == "call.turn":
            row = await _turn(s, cid, ev["seq"]) or db.CallTurn(call_id=cid, seq=ev["seq"])
            row.role, row.text = ev["role"], redact(ev.get("text") or "")[0]        # live text is not yet redacted
            row.t_start, row.interrupted, row.asr_confidence = ev.get("t"), bool(ev.get("interrupted")), ev.get("asr_confidence")
            s.add(row)
            call.turns = max(call.turns or 0, ev["seq"] + 1)
        elif t == "call.turn_update":
            row = await _turn(s, cid, ev["seq"])
            if row:
                row.text, row.interrupted = redact(ev.get("text") or "")[0], bool(ev.get("interrupted"))
        elif t == "call.turn_retract":
            row = await _turn(s, cid, ev["seq"])
            if row:
                await s.delete(row)
        elif t == "call.ended":
            # the final record is authoritative (redacted, with exact timings): rewrite the call and its turns from it
            raw = await blobs().get(ev["record_key"]) if ev.get("record_key") else None
            rec = json.loads(raw) if raw else None
            if rec:
                for k, v in columns(rec).items():
                    if v is not None or k in ("score", "qualified", "latency_p50_ms"):
                        setattr(call, k, v)
                await s.execute(delete(db.CallTurn).where(db.CallTurn.call_id == cid))
                for i, tr in enumerate(rec.get("transcript", [])):
                    s.add(db.CallTurn(call_id=cid, seq=i, role=tr["role"], text=tr.get("text") or "", t_start=tr.get("t_start"),
                                      t_end=tr.get("t_end"), interrupted=bool(tr.get("interrupted")), asr_confidence=tr.get("asr_confidence")))
            call.status = "ended" if call.status != "scored" else call.status
            call.end_reason = ev.get("reason") or call.end_reason
            call.record_key, call.audio_key = ev.get("record_key") or call.record_key, ev.get("audio_key") or call.audio_key
        elif t == "call.scored":
            card = ev["card"]
            sc = await s.get(db.Scorecard, cid)
            if sc is None:
                s.add(db.Scorecard(call_id=cid, card=card))
            else:
                sc.card = {**card, **({"audit": sc.card["audit"]} if "audit" in sc.card and "audit" not in card else {})}
            j = card.get("judge") or {}
            call.score = j.get("overall") if isinstance(j.get("overall"), (int, float)) else None
            call.outcome = j.get("outcome") or call.outcome
            call.status = "scored"
        elif t == "call.audited":
            sc = await s.get(db.Scorecard, cid)
            if sc is not None:
                sc.card = {**sc.card, "audit": ev["audit"]}
            call.audit_verdict = (ev.get("audit") or {}).get("verdict") or ""
        await s.commit()


# ------------------------------------------------------------------ post-call: scorecard + audit
async def postcall(ev: dict):
    if ev.get("type") != "call.ended":
        return
    cid, b = ev["call_id"], bus()
    try:
        raw = await blobs().get(ev.get("record_key") or "")
        rec = json.loads(raw) if raw else None
        if not rec or len(rec.get("transcript", [])) < 2:
            return
        from app.analysis import audit, scorecard
        from app.providers import make_judge_llm
        card = await scorecard.build(make_judge_llm(), rec)
        await blobs().put(score_key(cid), json.dumps(card, ensure_ascii=False, indent=2).encode())
        await b.publish(CALLS, {"type": "call.scored", "call_id": cid, "card": card})
        await b.publish_result(cid, {"type": "scorecard", **card})
        if any(t["role"] == "user" for t in rec["transcript"]):
            path, tmp = blobs().local_path(ev.get("audio_key") or ""), None
            if path is None and ev.get("audio_key"):                       # S3: the auditor reads a local copy
                data = await blobs().get(ev["audio_key"])
                if data:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:   # removed in finally
                        tmp.write(data)
                    path = tmp.name
            try:
                if path:
                    card["audit"] = ({"verdict": "no_quantity_to_verify", "auditor": "fake", "flags": []}
                                     if settings.fake_providers else await audit.run(rec, path))
                    await blobs().put(score_key(cid), json.dumps(card, ensure_ascii=False, indent=2).encode())
                    await b.publish(CALLS, {"type": "call.audited", "call_id": cid, "audit": card["audit"]})
                    await b.publish_result(cid, {"type": "audit", **card["audit"]})
            except Exception as e:
                log.warning("audit failed for %s: %s", cid, e)
            finally:
                if tmp:
                    os.unlink(tmp.name)
    finally:
        await b.publish_result(cid, {"type": "done"})


# ------------------------------------------------------------------ alerts
async def _alert(kind: str, severity: str, call_id: str, detail: str):
    log.warning("ALERT %s [%s] %s %s", kind, severity, call_id, detail[:160])
    async with db.session() as s:
        s.add(db.Alert(kind=kind, severity=severity, call_id=call_id or "", detail=detail[:2000]))
        await s.commit()


async def alerts(ev: dict):
    t, cid = ev.get("type"), ev.get("call_id", "")
    if t == "call.metrics":
        v = ev.get("voice_to_voice_ms") or 0
        if v > SLOW_TURN_MS and not ev.get("overlap"):
            await _alert("slow_turn", "warn", cid, f"turn {ev.get('turn')}: {v:.0f} ms voice-to-voice "
                         f"(endpoint {ev.get('endpoint_ms', 0):.0f}, LLM {ev.get('llm_ttft_ms', 0):.0f}, TTS {ev.get('tts_ttfb_ms', 0):.0f})")
    elif t == "call.event":
        kind = ev.get("kind")
        if kind in ("error", "llm_fallback", "abuse", "max_duration"):
            await _alert(kind, "crit" if kind == "error" else "warn", cid, str(ev.get("detail") or ""))
    elif t == "call.ended":
        if (ev.get("turns") or 0) < 2 and (ev.get("duration_s") or 0) > 20:
            await _alert("no_conversation", "warn", cid, f"{ev.get('duration_s')} s call with {ev.get('turns')} turns")
        if ev.get("reason") == "worker_error":
            await _alert("call_failed", "crit", cid, str(ev.get("detail") or ""))


# ------------------------------------------------------------------ lost calls
LOST_AFTER_S = float(os.getenv("LOST_CALL_AFTER_S", "60"))


async def reap_lost_calls() -> int:
    """A call whose worker died (crash, kill -9, lost host) never publishes call.ended: its row would stay "live"
    for ever. A live call refreshes its entry in the live state every few seconds (TTL 30 s); a "live" row with no
    such entry for LOST_AFTER_S is closed as worker_lost and raises an alert. Its turns are already in the database
    (they were written as the call went), so the transcript survives the crash; only the recording is lost."""
    from app.platform import live
    alive = {c["call_id"] for c in await live.live_calls()}
    cutoff = db.now() - LOST_AFTER_S
    async with db.session() as s:
        rows = (await s.execute(select(db.Call).where(db.Call.status == "live", db.Call.started_at < cutoff))).scalars().all()
        lost = [c for c in rows if c.id not in alive]
        for c in lost:
            c.status, c.end_reason, c.ended_at = "ended", "worker_lost", db.now()
            c.duration_s = c.duration_s or round(db.now() - c.started_at, 2)
        await s.commit()
    for c in lost:
        await _alert("worker_lost", "crit", c.id, f"no heartbeat from worker {c.worker_id or '?'}: call closed with {c.turns} turns saved")
    return len(lost)


async def reaper_loop(every_s: float = 20.0):
    while True:
        await asyncio.sleep(every_s)
        try:
            n = await reap_lost_calls()
            if n:
                log.warning("closed %d call(s) whose worker disappeared", n)
        except Exception as e:
            log.warning("reaper failed: %s", e)


async def actions(ev: dict):
    from app.platform.actions import consumer
    await consumer(ev)


CONSUMERS = {"db": (db_writer, 1), "postcall": (postcall, int(os.getenv("POSTCALL_CONCURRENCY", "4"))), "alerts": (alerts, 1),
             "actions": (actions, 2)}


async def run_consumers(stop: asyncio.Event | None = None, name: str = "local") -> list[asyncio.Task]:
    tasks = []
    for group, (handler, n) in CONSUMERS.items():
        for i in range(n):
            tasks.append(asyncio.create_task(bus().consume(CALLS, group, f"{name}-{group}-{i}", handler, stop),
                                             name=f"consumer-{group}-{i}"))
    return tasks


async def main():
    """ROLE=consumers: run only the consumers (python -m app.platform.consumers)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    await db.init_db()
    tasks = await run_consumers(name=os.getenv("HOSTNAME", "consumers"))
    tasks.append(asyncio.create_task(reaper_loop()))
    log.info("consumers running: %s (bus: %s)", ", ".join(CONSUMERS), "redis" if settings.redis_url else "in-process")
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())
