"""Read APIs behind the operator console: call library, analytics, lead export, quality results, control tower,
plus the agent builder and phone numbers (app/platform). Calls come from the database (written by the bus
consumers); full records and recordings come from the blob store."""
from __future__ import annotations

import csv
import io
import json
import statistics
from datetime import datetime

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from sqlalchemy import desc, select

from app.analysis.compliance import CALLING_WINDOW, within_calling_window
from app.config import ROOT, settings
from app.platform import agents, auth, db, live
from app.platform.blobs import blobs, score_key
from app.platform.bus import bus
from app.platform.summary import MODE_LABEL

router = APIRouter(prefix="/api")
PROVIDER_STATUS: dict[str, str] = {}          # filled by the boot-time probe in app/server.py


def _summary(c: db.Call) -> dict:
    return {
        "call_id": c.id, "mode": c.mode, "mode_label": MODE_LABEL.get(c.mode, c.mode), "title": c.title, "who": c.who,
        "industry": c.industry, "created_at": datetime.fromtimestamp(c.started_at or 0).isoformat(timespec="seconds"),
        "duration_s": c.duration_s, "turns": c.turns, "languages": ["Hinglish"], "score": c.score, "outcome": c.outcome or None,
        "audit": c.audit_verdict or None, "lead": c.lead, "qualified": c.qualified, "handoff": c.handoff,
        "latency_p50": c.latency_p50_ms, "experiment": c.experiment, "providers": c.providers, "source": c.source,
        "channel": c.channel, "status": c.status, "agent_id": c.agent_id, "agent_version": c.agent_version,
        "has_audio": bool(c.audio_key),
    }


def biz(req: Request) -> str:
    """The caller's business (tenant): set by the gateway's auth middleware."""
    p = getattr(req.state, "principal", None)
    return p.business_id if p else agents.DEFAULT_BUSINESS[0]


def actor(req: Request):
    return getattr(req.state, "principal", None)


def _owned(row_business: str | None, business_id: str) -> bool:
    return (row_business or agents.DEFAULT_BUSINESS[0]) == business_id     # pre-platform rows belong to the default


async def _call_of(call_id: str, business_id: str) -> db.Call:
    async with db.session() as s:
        c = await s.get(db.Call, call_id)
    if c is not None and not _owned(c.business_id, business_id):
        raise HTTPException(404)                                         # another business's call: does not exist
    return c


async def _rows(include_tests: bool = False, mode: str | None = None, business_id: str | None = None) -> list[db.Call]:
    q = select(db.Call).where(db.Call.turns >= 2, db.Call.status != "live").order_by(desc(db.Call.started_at))
    if business_id == agents.DEFAULT_BUSINESS[0]:
        q = q.where((db.Call.business_id == business_id) | (db.Call.business_id.is_(None)))
    elif business_id:
        q = q.where(db.Call.business_id == business_id)
    if not include_tests:
        q = q.where(db.Call.source != "simulator")
    if mode:
        q = q.where(db.Call.mode == mode)
    async with db.session() as s:
        return list((await s.execute(q)).scalars().all())


@router.get("/calls")
async def calls(req: Request, include_tests: bool = False, agent_id: str | None = None):
    rows = await _rows(include_tests, business_id=biz(req))
    return [_summary(c) for c in rows if not agent_id or c.agent_id == agent_id]


@router.get("/calls/{call_id}")
async def call(call_id: str, req: Request):
    await _call_of(call_id, biz(req))
    async with db.session() as s:
        c = await s.get(db.Call, call_id)
        sc = await s.get(db.Scorecard, call_id)
    raw = await blobs().get(c.record_key) if c and c.record_key else await blobs().get(f"calls/{call_id}.json")
    if raw is None:
        raise HTTPException(404)
    card = sc.card if sc else None
    if card is None:
        b = await blobs().get(score_key(call_id))
        card = json.loads(b) if b else None
    return {"call": json.loads(raw), "scorecard": card}


@router.get("/calls/{call_id}/audio")
async def call_audio(call_id: str, req: Request):
    if not call_id.replace("-", "").isalnum():
        raise HTTPException(404)
    await _call_of(call_id, biz(req))
    key = f"calls/{call_id}.wav"
    p = blobs().local_path(key)
    if p is not None:
        return FileResponse(p, media_type="audio/wav")
    url = await blobs().url(key)                          # public S3: the browser fetches it directly, pre-signed
    if url:
        return RedirectResponse(url)
    data = await blobs().get(key)                         # private store: streamed through the gateway
    if data:
        return Response(data, media_type="audio/wav")
    raise HTTPException(404)


@router.get("/analytics")
async def analytics(req: Request):
    rows = [_summary(c) for c in await _rows(business_id=biz(req))]
    buyer = [r for r in rows if r["mode"] == "buyer_qualification"]
    scored = [r["score"] for r in rows if isinstance(r["score"], (int, float))]
    audited = [r for r in rows if r["audit"] in ("verified", "needs_review")]
    lat = sorted(r["latency_p50"] for r in rows if r["latency_p50"])
    by_day: dict[str, int] = {}
    for r in rows:
        by_day[r["created_at"][:10]] = by_day.get(r["created_at"][:10], 0) + 1
    return {
        "total_calls": len(rows),
        "by_mode": {MODE_LABEL[m]: sum(r["mode"] == m for r in rows) for m in MODE_LABEL},
        "qualification_rate": round(sum(bool(r["qualified"]) for r in buyer) / len(buyer), 3) if buyer else None,
        "avg_score": round(statistics.mean(scored), 1) if scored else None,
        "audit_verified_rate": round(sum(r["audit"] == "verified" for r in audited) / len(audited), 3) if audited else None,
        "audited_calls": len(audited),
        "handoffs": sum(r["handoff"] for r in rows),
        "latency_p50_ms": lat[len(lat) // 2] if lat else None,
        "avg_duration_s": round(statistics.mean(r["duration_s"] for r in rows if r["duration_s"]), 1) if rows else None,
        "calls_per_day": dict(sorted(by_day.items())[-14:]),
        "score_trend": [{"call_id": r["call_id"], "score": r["score"]} for r in reversed(rows) if r["score"] is not None][-20:],
        "experiments": ab_results(rows),
    }


def ab_results(rows: list[dict]) -> list[dict]:
    """Live A/B: per experiment and arm, calls, mean score, meeting/qualified rate and median latency. Arms are
    assigned at random per call, so the difference is the setting's effect plus noise; small n is flagged."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        ex = r.get("experiment") or {}
        if ex.get("name") and ex.get("arm"):
            groups.setdefault((ex["name"], ex["setting"], ex["arm"], str(ex.get("value"))), []).append(r)
    out = []
    for (name, setting, arm, value), rs in sorted(groups.items()):
        sc = [r["score"] for r in rs if isinstance(r["score"], (int, float))]
        lat = sorted(r["latency_p50"] for r in rs if r["latency_p50"])
        win = [r for r in rs if r["outcome"] in ("meeting_booked",) or r["qualified"]]
        out.append({"name": name, "setting": setting, "arm": arm, "value": value, "calls": len(rs),
                    "mean_score": round(statistics.mean(sc), 1) if sc else None,
                    "success_rate": round(len(win) / len(rs), 3), "latency_p50_ms": lat[len(lat) // 2] if lat else None,
                    "enough_data": len(rs) >= 30})
    return out


@router.get("/leads.csv")
async def leads_csv(req: Request):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["call_id", "created_at", "buyer", "product", "specs", "quantity", "unit", "city", "timeline", "purpose",
                "quantity_confirmed", "audit", "qa_score"])
    for c in await _rows(mode="buyer_qualification", business_id=biz(req)):
        s = c.slots or {}
        q = s.get("quantity") if isinstance(s.get("quantity"), dict) else {}
        w.writerow([c.id, datetime.fromtimestamp(c.started_at or 0).isoformat(timespec="seconds"), c.who, s.get("product") or "",
                    json.dumps(s.get("specs") or {}, ensure_ascii=False), q.get("value", ""), q.get("unit", ""),
                    s.get("city") or "", s.get("timeline") or "", s.get("purpose") or "", s.get("confirmed_quantity"),
                    c.audit_verdict, c.score if c.score is not None else ""])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=indiamart_leads.csv"})


# ------------------------------------------------------------------ agent builder
@router.get("/agents")
async def list_agents(req: Request, include_archived: bool = False):
    return [a for a in await agents.list_agents(include_archived) if a["business_id"] == biz(req)]


async def _agent_of(agent_id: str, req: Request) -> dict:
    a = next((x for x in await agents.list_agents(True) if x["id"] == agent_id and x["business_id"] == biz(req)), None)
    if a is None:
        raise HTTPException(404)
    return a


@router.get("/agents/{agent_id}")
async def get_agent(agent_id: str, req: Request):
    a = await _agent_of(agent_id, req)
    return {**a, "versions": await agents.versions(agent_id)}


async def _body(req: Request) -> dict:
    try:
        b = await req.json()
    except Exception as e:
        raise HTTPException(400, "body must be JSON") from e
    if not isinstance(b, dict) or not isinstance(b.get("config"), dict):
        raise HTTPException(400, "body needs a config object")
    return b


@router.post("/agents")
async def create_agent(req: Request):
    b = await _body(req)
    kind, name = b.get("kind"), (b.get("name") or "").strip()
    errs = agents.validate(kind, b["config"]) + ([] if name else ["name is required"])
    if errs:
        return JSONResponse({"errors": errs}, status_code=422)
    out = await agents.create(kind, name, b["config"], business_id=biz(req))
    await auth.audit(actor(req), "agent.create", out.get("id", ""), {"kind": kind, "name": name})
    return out


@router.put("/agents/{agent_id}")
async def update_agent(agent_id: str, req: Request):
    b = await _body(req)
    cur = await _agent_of(agent_id, req)
    errs = agents.validate(cur["kind"], b["config"])
    if errs:
        return JSONResponse({"errors": errs}, status_code=422)
    out = await agents.update(agent_id, (b.get("name") or "").strip() or None, b["config"], b.get("note", ""))
    await auth.audit(actor(req), "agent.update", agent_id, {"version": (out or {}).get("version"), "note": b.get("note", "")})
    return out


@router.post("/agents/{agent_id}/check")
async def check_agent(agent_id: str, req: Request):
    """Pre-publish checks for a draft config (nothing is saved)."""
    b = await _body(req)
    cur = await _agent_of(agent_id, req)
    return agents.check(cur["kind"], b["config"], cur["config"])


@router.post("/agents/{agent_id}/rollback/{version}")
async def rollback_agent(agent_id: str, version: int, req: Request):
    await _agent_of(agent_id, req)
    if not await agents.set_current(agent_id, version):
        raise HTTPException(404)
    await auth.audit(actor(req), "agent.rollback", agent_id, {"version": version})
    return {"ok": True, "version": version}


@router.post("/agents/{agent_id}/archive")
async def archive_agent(agent_id: str, req: Request):
    await _agent_of(agent_id, req)
    b = await req.json() if (await req.body()) else {}
    if not await agents.archive(agent_id, bool(b.get("archived", True))):
        raise HTTPException(404)
    await auth.audit(actor(req), "agent.archive", agent_id, {"archived": bool(b.get("archived", True))})
    return {"ok": True}


@router.get("/numbers")
async def list_numbers(req: Request):
    return [n for n in await agents.list_numbers() if n["business_id"] == biz(req)]


@router.put("/numbers/{number}")
async def put_number(number: str, req: Request):
    b = await req.json()
    if not agents.E164.match(number):
        return JSONResponse({"errors": ["number must be in E.164 form, e.g. +918047000000"]}, status_code=422)
    if b.get("agent_id"):
        try:
            await _agent_of(b["agent_id"], req)
        except HTTPException:
            return JSONResponse({"errors": ["unknown agent"]}, status_code=422)
    out = await agents.put_number(number, b.get("agent_id") or None, b.get("provider") or "exotel", business_id=biz(req))
    if out is None:
        return JSONResponse({"errors": ["that number belongs to another account"]}, status_code=409)
    await auth.audit(actor(req), "number.put", number, {"agent_id": b.get("agent_id")})
    return out


@router.delete("/numbers/{number}")
async def delete_number(number: str, req: Request):
    if not await agents.delete_number(number, business_id=biz(req)):
        raise HTTPException(404)
    await auth.audit(actor(req), "number.delete", number)
    return {"ok": True}


# ------------------------------------------------------------------ live operations
@router.get("/live")
async def live_board():
    async with db.session() as s:
        al = (await s.execute(select(db.Alert).order_by(desc(db.Alert.at)).limit(30))).scalars().all()
    return {"workers": await live.workers(), "calls": await live.live_calls(),
            "bus": {"backend": "redis" if settings.redis_url else "in-process", "lag": await bus().lag()},
            "alerts": [{"at": a.at, "kind": a.kind, "severity": a.severity, "call_id": a.call_id, "detail": a.detail} for a in al],
            "role": settings.role}


RUN_NAMES = {   # gym tag -> what was compared (seed 101 = the fixed 30-scenario evaluation set)
    "baseline": ("Groq qwen3.8-27B", "eval"), "sarvam-baseline": ("Sarvam 105B", "eval"),
    "sarvam-v2-conflictlock": ("Sarvam 105B + confirmed-entity lock", "eval"),
    "student-base": ("On-device Qwen3-4B, base", "student"), "student-sft": ("On-device Qwen3-4B + SFT", "student"),
    "student-dpo": ("On-device Qwen3-4B + SFT + DPO v1", "student"),
    "student-dpo-v2": ("On-device Qwen3-4B + SFT + DPO v2", "student"),
    "datagen-1": ("Training-data generation (seed 202)", "data"), "datagen-2": ("Training-data generation (seed 303)", "data"),
    "datagen-3": ("Training-data generation (seed 404)", "data"),
}


@router.get("/quality")
async def quality():
    runs = []
    for d in sorted((ROOT / "data" / "gym").iterdir()):
        tag = d.name[16:]
        if tag not in RUN_NAMES:
            continue
        p = d / "summary_rescored.json" if (d / "summary_rescored.json").exists() else d / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        if not s.get("n") or s["n"] < 5:
            continue
        name, kind = RUN_NAMES[tag]
        runs.append({"run": name, "kind": kind, "tag": tag, "n": s["n"],
                     "qualification": s.get("full_qualification_rate"), "quantity": s.get("quantity_accuracy"),
                     "asr_recovery": s.get("asr_quantity_error_recovery_rate"), "judge": s.get("judge_mean"),
                     "handoff": s.get("handoff_accuracy"), "by_trait": s.get("qualification_rate_by_trait", {})})
    order = {"eval": 0, "student": 1, "data": 2}
    runs.sort(key=lambda r: (order[r["kind"]], list(RUN_NAMES).index(r["tag"])))
    real = ROOT / "data" / "asr" / "real" / "results.json"
    return {"gym_runs": runs, "asr_real_voice": json.loads(real.read_text())["scores"] if real.exists() else None,
            "trainer_sim": _latest_trainer_sim()}


def _latest_trainer_sim() -> dict | None:
    """Most complete expert-vs-weak simulation run (gym/trainer_sim.py)."""
    best = None
    for d in (ROOT / "data" / "gym").glob("*-trainer-sim"):
        f = d / "results.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if "error" not in r and r.get("level") in ("expert", "weak")]
        if {r["level"] for r in rows} == {"expert", "weak"} and (best is None or len(rows) >= len(best[1])):
            best = (d.name, rows)
    if not best:
        return None
    return {"run": best[0], "rows": [{k: r.get(k) for k in ("persona", "level", "outcome", "overall", "trainee_turns")}
                                     for r in best[1]]}


@router.get("/control")
async def control():
    return {
        "providers": {"stt": settings.stt_provider, "talker": settings.talker, "state": settings.state_llm,
                      "judge": settings.judge_llm, "tts": settings.tts_provider},
        "provider_status": PROVIDER_STATUS,
        "turn_taking": {"endpoint_ms": settings.endpoint_silence_ms, "endpoint_incomplete_ms": settings.endpoint_silence_incomplete_ms,
                        "soft_pause_ms": settings.tt.soft_pause_min_speech_ms,
                        "resume_after_s": settings.tt.soft_pause_resume_after_s, "vad_threshold": settings.vad_threshold},
        "compliance": {"calling_window": f"{CALLING_WINDOW[0]:%H:%M}-{CALLING_WINDOW[1]:%H:%M}",
                       "inside_window_now": within_calling_window(), "pii_redaction": True,
                       "recording": "stereo WAV, local disk", "human_handoff": "confidence + intent based"},
        "platform": {"role": settings.role, "database": settings.database_url.split("://")[0].split("+")[0],
                     "bus": "redis streams" if settings.redis_url else "in-process",
                     "blobs": "s3" if settings.blob_url.startswith("s3://") else "local disk",
                     "worker_capacity": settings.worker_capacity},
    }


# ================================================================= scoreboard + gold set
_REC_CACHE: dict[str, tuple[dict, dict | None]] = {}      # ended calls never change: record + scorecard


async def _record_and_card(c: db.Call) -> tuple[dict | None, dict | None]:
    hit = _REC_CACHE.get(c.id)
    if hit and (hit[1] is not None or c.status != "scored"):
        return hit
    raw = await blobs().get(c.record_key) if c.record_key else await blobs().get(f"calls/{c.id}.json")
    if raw is None:
        return None, None
    async with db.session() as s:
        sc = await s.get(db.Scorecard, c.id)
    card = sc.card if sc else None
    if card is None:
        b = await blobs().get(score_key(c.id))
        card = json.loads(b) if b else None
    _REC_CACHE[c.id] = (json.loads(raw), card)
    return _REC_CACHE[c.id]


def _gold_key(call_id: str) -> str:
    if not call_id.replace("-", "").isalnum():
        raise HTTPException(404)
    return f"gold/{call_id}.json"


@router.get("/scoreboard")
async def scoreboard(req: Request, channel: str = "all", days: int = 30, agent_id: str | None = None,
                     mode: str | None = None):
    """The fixed metric table (app/analysis/callmetrics.py) over real calls, with targets, per-stage latency and the
    gold-set numbers. channel: phone | web | all."""
    import time as _t
    from app.analysis import callmetrics, gold
    since = _t.time() - days * 86400
    per_call, scored = [], []
    for c in await _rows(mode=mode, business_id=biz(req)):
        if (c.started_at or 0) < since or (agent_id and c.agent_id != agent_id):
            continue
        # rows know phone vs browser; web vs webrtc is only in the record (filtered below)
        if channel not in ("all", "web", "webrtc") and (c.channel or "web") != channel:
            continue
        rec, card = await _record_and_card(c)
        if rec is None:
            continue
        m = callmetrics.call_metrics(rec, card)
        if channel != "all" and m["channel"] != channel:      # web vs webrtc is known from the record, not the row
            continue
        per_call.append(m)
        g = await blobs().get(_gold_key(c.id))
        if g:
            scored.append(gold.score(json.loads(g), card))
    gs = gold.summarize(scored)
    board = callmetrics.summarize(per_call, gs)
    rows = [{k: v for k, v in m.items() if k not in ("v2v", "stages", "providers")} | {"gold": any(s["call_id"] == m["call_id"] for s in scored)}
            for m in per_call]
    return {"channel": channel, "days": days, **board, "gold": gs, "per_call": rows[:200],
            "budgets": {"endpoint": 200, "stt": 50, "llm": 250, "tts": 200, "net": 100}}   # disjoint: they add up to 800 ms


@router.get("/gold/{call_id}")
async def get_gold(call_id: str, req: Request):
    await _call_of(call_id, biz(req))
    from app.analysis import gold
    b = await blobs().get(_gold_key(call_id))
    async with db.session() as s:
        c = await s.get(db.Call, call_id)
    rec, card = await _record_and_card(c) if c else (None, None)
    if b:
        label = json.loads(b)
        return {"label": label, "saved": True, "score": gold.score(label, card)}
    if rec is None:
        raise HTTPException(404)
    return {"label": gold.template(rec, card), "saved": False, "score": None}


@router.put("/gold/{call_id}")
async def put_gold(call_id: str, req: Request):
    await _call_of(call_id, biz(req))
    from app.analysis import gold
    try:
        label = await req.json()
    except Exception as e:
        raise HTTPException(400, "body must be JSON") from e
    if not isinstance(label, dict) or label.get("call_id") != call_id or not isinstance(label.get("turns"), list):
        raise HTTPException(400, "label must carry this call_id and a turns list")
    label = gold.stamp({k: label.get(k) for k in ("call_id", "channel", "turns", "slots", "slots_checked", "notes")})
    await blobs().put(_gold_key(call_id), json.dumps(label, ensure_ascii=False, indent=1).encode())
    await auth.audit(actor(req), "gold.label", call_id, {"turns": len(label.get("turns") or []),
                                                         "slots_checked": bool(label.get("slots_checked"))})
    async with db.session() as s:
        c = await s.get(db.Call, call_id)
    card = (await _record_and_card(c))[1] if c else None
    return {"ok": True, "score": gold.score(label, card)}


# ================================================================= team, API keys, audit (admin)
@router.get("/team")
async def team(req: Request):
    async with db.session() as s:
        rows = (await s.execute(select(db.Membership, db.User).join(db.User, db.User.id == db.Membership.user_id)
                                .where(db.Membership.business_id == biz(req)).order_by(db.User.created_at))).all()
    return [{"user_id": u.id, "email": u.email, "name": u.name, "role": m.role, "active": bool(u.pw_hash) and not u.disabled,
             "invited": not u.pw_hash, "last_login_at": u.last_login_at} for m, u in rows]


@router.post("/team")
async def invite(req: Request):
    b = await req.json()
    email, role = str(b.get("email", "")).strip().lower(), b.get("role", "viewer")
    if "@" not in email or role not in auth.ROLES:
        return JSONResponse({"errors": [f"a valid email and a role ({', '.join(auth.ROLES)}) are required"]}, status_code=422)
    u, token = await auth.create_user(email, str(b.get("name", "")), biz(req), role)
    await auth.audit(actor(req), "team.invite", email, {"role": role})
    base = str(req.base_url).rstrip("/")
    return {"user_id": u.id, "email": u.email, "role": role,
            "setup_link": f"{base}/#/setup/{token}" if token else None}   # shown once; the person sets their password


@router.put("/team/{user_id}")
async def set_role(user_id: str, req: Request):
    role = (await req.json()).get("role")
    if role not in auth.ROLES:
        return JSONResponse({"errors": [f"role must be one of {auth.ROLES}"]}, status_code=422)
    async with db.session() as s:
        m = await s.get(db.Membership, (user_id, biz(req)))
        if m is None:
            raise HTTPException(404)
        admins = (await s.execute(select(db.Membership).where(db.Membership.business_id == biz(req),
                                                              db.Membership.role == "admin"))).scalars().all()
        if m.role == "admin" and role != "admin" and len(admins) == 1:
            return JSONResponse({"errors": ["the last admin cannot be demoted"]}, status_code=409)
        m.role = role
        await s.commit()
    await auth.audit(actor(req), "team.role", user_id, {"role": role})
    return {"ok": True}


@router.delete("/team/{user_id}")
async def remove_member(user_id: str, req: Request):
    p = actor(req)
    if p and p.user_id == user_id:
        return JSONResponse({"errors": ["you cannot remove yourself"]}, status_code=409)
    async with db.session() as s:
        m = await s.get(db.Membership, (user_id, biz(req)))
        if m is None:
            raise HTTPException(404)
        await s.delete(m)
        await s.commit()
    await auth.audit(p, "team.remove", user_id)
    return {"ok": True}


@router.get("/keys")
async def list_keys(req: Request):
    async with db.session() as s:
        rows = (await s.execute(select(db.ApiKey).where(db.ApiKey.business_id == biz(req))
                                .order_by(desc(db.ApiKey.created_at)))).scalars().all()
    return [{"id": k.id, "name": k.name, "prefix": k.prefix, "role": k.role, "created_at": k.created_at,
             "last_used_at": k.last_used_at, "revoked": k.revoked, "created_by": k.created_by} for k in rows]


@router.post("/keys")
async def new_key(req: Request):
    b = await req.json()
    role = b.get("role", "operator")
    if role not in auth.ROLES or role == "admin":
        return JSONResponse({"errors": ["an API key can be viewer, operator or builder"]}, status_code=422)
    p = actor(req)
    k, key = await auth.create_key(biz(req), str(b.get("name", ""))[:200] or "API key", role, p.actor if p else "")
    await auth.audit(p, "key.create", k.prefix, {"name": k.name, "role": role})
    return {"id": k.id, "prefix": k.prefix, "role": role, "key": key}          # the only time the key is shown


@router.delete("/keys/{key_id}")
async def revoke_key(key_id: str, req: Request):
    async with db.session() as s:
        k = await s.get(db.ApiKey, key_id)
        if k is None or k.business_id != biz(req):
            raise HTTPException(404)
        k.revoked = True
        await s.commit()
    await auth.audit(actor(req), "key.revoke", k.prefix)
    return {"ok": True}


@router.get("/audit")
async def audit_log(req: Request, limit: int = 200):
    async with db.session() as s:
        rows = (await s.execute(select(db.AuditLog).where(db.AuditLog.business_id == biz(req))
                                .order_by(desc(db.AuditLog.at)).limit(min(limit, 1000)))).scalars().all()
    return [{"at": a.at, "actor": a.actor, "action": a.action, "target": a.target, "detail": a.detail, "ip": a.ip}
            for a in rows]


# ================================================================= integrations (webhook) + per-call actions
@router.get("/calls/{call_id}/actions")
async def call_actions(call_id: str, req: Request):
    await _call_of(call_id, biz(req))
    async with db.session() as s:
        rows = (await s.execute(select(db.ToolRun).where(db.ToolRun.call_id == call_id).order_by(db.ToolRun.at))).scalars().all()
    return [{"tool": r.tool, "event": (r.payload or {}).get("event"), "status": r.status, "attempts": r.attempts,
             "response": r.response, "data": (r.payload or {}).get("data"), "at": r.at} for r in rows]


def _integration_json(i: db.Integration | None) -> dict:
    from app.platform.actions import EVENTS
    return {"webhook_url": i.webhook_url if i else "", "events": (i.events if i and i.events is not None else list(EVENTS.values())),
            "all_events": list(EVENTS.values()), "has_secret": bool(i and i.webhook_secret)}


@router.get("/integrations")
async def get_integrations(req: Request):
    async with db.session() as s:
        return _integration_json(await s.get(db.Integration, biz(req)))


@router.put("/integrations")
async def put_integrations(req: Request):
    import secrets as _secrets
    from app.platform.actions import EVENTS, check_url
    b = await req.json()
    url = str(b.get("webhook_url") or "").strip()
    if url:
        bad = check_url(url)
        if bad:
            return JSONResponse({"errors": [bad]}, status_code=422)
    events = b.get("events")
    if events is not None and not set(events) <= set(EVENTS.values()):
        return JSONResponse({"errors": [f"events must be among {sorted(EVENTS.values())}"]}, status_code=422)
    new_secret = None
    async with db.session() as s:
        i = await s.get(db.Integration, biz(req))
        if i is None:
            i = db.Integration(business_id=biz(req))
            s.add(i)
        i.webhook_url, i.events, i.updated_at = url, events, db.now()
        if url and (not i.webhook_secret or b.get("rotate_secret")):
            new_secret = i.webhook_secret = "whsec_" + _secrets.token_urlsafe(32)
        await s.commit()
        out = _integration_json(i)
    await auth.audit(actor(req), "integration.update", url[:120], {"events": events, "secret_rotated": bool(new_secret)})
    return {**out, "secret": new_secret}        # the signing secret is shown only when created or rotated


@router.post("/integrations/test")
async def test_integration(req: Request):
    from app.platform.actions import deliver
    async with db.session() as s:
        i = await s.get(db.Integration, biz(req))
    if not i or not i.webhook_url:
        return JSONResponse({"errors": ["set a webhook URL first"]}, status_code=422)
    status, attempts, resp = await deliver(db.Integration(business_id=i.business_id, webhook_url=i.webhook_url,
                                                          webhook_secret=i.webhook_secret, events=None),
                                           "test.ping", {"event": "test.ping", "business_id": i.business_id,
                                                         "data": {"message": "hello from Asha Voice"}})
    await auth.audit(actor(req), "integration.test", i.webhook_url[:120], {"status": status})
    return {"status": status, "attempts": attempts, "response": resp}
