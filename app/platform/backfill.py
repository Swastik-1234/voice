"""Imports call records saved before the platform (data/calls/*.json + .score.json) into the database.

Runs automatically on first boot when the calls table is empty; re-run any time with
    python -m app.platform.backfill [--force]
It is idempotent (rows are replaced, never duplicated). Old calls are mapped to the built-in agent they used.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys

from sqlalchemy import delete, func, select

from app.config import settings
from app.platform import agents, db
from app.platform.summary import columns

log = logging.getLogger("backfill")


def _agent_for(rec: dict) -> str | None:
    c = rec.get("context") or {}
    legacy = {"trainer": c.get("id"), "buyer_qualification": c.get("searched"), "seller_pitch": c.get("seller_name")}.get(rec.get("mode"))
    return agents.LEGACY.get((rec.get("mode"), legacy))


async def import_calls(force: bool = False) -> int:
    calls_dir = settings.calls_dir
    async with db.session() as s:
        if not force and (await s.execute(select(func.count()).select_from(db.Call))).scalar():
            return 0
    n = 0
    for p in sorted(calls_dir.glob("*.json")):
        if p.name.endswith(".score.json"):
            continue
        try:
            rec = json.loads(p.read_text())
        except Exception as e:
            log.warning("skipped %s: %s", p.name, e)
            continue
        cid = p.stem                                     # the file name is the source of truth for the id
        sp = p.with_name(cid + ".score.json")
        card = json.loads(sp.read_text()) if sp.exists() else None
        cols = columns({**rec, "call_id": cid}, card)
        cols["agent_id"] = cols.get("agent_id") or _agent_for(rec)
        cols["agent_version"] = cols.get("agent_version") or (1 if cols["agent_id"] else None)   # pre-platform calls ran v1
        cols["business_id"] = cols.get("business_id") or agents.DEFAULT_BUSINESS[0]
        async with db.session() as s:
            await s.execute(delete(db.CallTurn).where(db.CallTurn.call_id == cid))
            await s.execute(delete(db.Scorecard).where(db.Scorecard.call_id == cid))
            call = await s.get(db.Call, cid) or db.Call(id=cid)
            for k, v in cols.items():
                setattr(call, k, v)
            call.status = "scored" if card else "ended"
            call.record_key = f"calls/{cid}.json"
            call.audio_key = f"calls/{cid}.wav" if (calls_dir / f"{cid}.wav").exists() else ""
            s.add(call)
            await s.flush()
            for i, t in enumerate(rec.get("transcript", [])):
                s.add(db.CallTurn(call_id=cid, seq=i, role=t["role"], text=t.get("text") or "", t_start=t.get("t_start"),
                                  t_end=t.get("t_end"), interrupted=bool(t.get("interrupted")), asr_confidence=t.get("asr_confidence")))
            if card:
                s.add(db.Scorecard(call_id=cid, card=card))
            await s.commit()
        n += 1
    log.info("imported %d saved calls into the database", n)
    return n


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    await db.init_db()
    await agents.seed()
    try:
        print(f"imported {await import_calls(force='--force' in sys.argv)} calls")
    finally:
        await db.reset_engine()                  # close the pool so the process can exit


if __name__ == "__main__":
    asyncio.run(main())
