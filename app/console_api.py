"""Read APIs behind the operator console: call library, analytics, lead export, quality results, control tower.
Everything is computed from the files the system already writes (data/calls, data/gym, data/asr)."""
from __future__ import annotations

import csv
import io
import json
import statistics
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response

from app.analysis.compliance import CALLING_WINDOW, within_calling_window
from app.config import ROOT, settings

router = APIRouter(prefix="/api")
PROVIDER_STATUS: dict[str, str] = {}          # filled by the boot-time probe in app/server.py
MODE_LABEL = {"buyer_qualification": "Buyer qualification", "seller_pitch": "Seller pitch", "trainer": "Sales training"}
INDUSTRY = {"PVC Pipe": "Pipes & Fittings", "Industrial Sewing Machine": "Industrial Machinery", "Cotton Fabric": "Textiles",
            "Capacitor": "Electrical", "Solar Panel": "Solar"}


def _calls(include_tests: bool = False) -> list[tuple[dict, dict | None]]:
    """Live calls only by default; automated simulator calls (synthetic caller + injected room noise, used to
    stress-test turn-taking) are kept for evaluation but hidden from the operator views."""
    out = []
    for p in sorted(settings.calls_dir.glob("*.json"), reverse=True):
        if p.name.endswith(".score.json"):
            continue
        try:
            rec = json.loads(p.read_text())
        except Exception:
            continue
        if rec.get("source") == "simulator" and not include_tests:
            continue
        sp = p.with_name(p.stem + ".score.json")
        out.append((rec, json.loads(sp.read_text()) if sp.exists() else None))
    return out


def _qualified(rec: dict) -> bool | None:
    if rec.get("mode") != "buyer_qualification":
        return None
    s = rec.get("slots") or {}
    return bool(s.get("product") and isinstance(s.get("quantity"), dict) and s["quantity"].get("value") and s.get("city"))


def _summary(rec: dict, card: dict | None) -> dict:
    s, c = rec.get("slots") or {}, rec.get("context") or {}
    judge = (card or {}).get("judge") or {}
    audit = (card or {}).get("audit") or {}
    q = s.get("quantity") if isinstance(s.get("quantity"), dict) else {}
    lead = " · ".join(str(x) for x in [s.get("product"), f"{q.get('value'):g} {q.get('unit') or ''}".strip()
                                         if q.get("value") is not None else None, s.get("city")] if x)
    who = c.get("buyer_name") or c.get("seller_name") or c.get("name") or ""
    created = rec.get("created_at") or datetime.strptime(rec["call_id"][:15], "%Y%m%d-%H%M%S").isoformat()
    lat = [m["voice_to_voice_ms"] for m in rec.get("metrics", []) if m.get("voice_to_voice_ms") and not m.get("overlap")]
    return {
        "call_id": rec["call_id"], "mode": rec.get("mode"), "mode_label": MODE_LABEL.get(rec.get("mode"), rec.get("mode")),
        "title": rec.get("title"), "who": who, "industry": INDUSTRY.get(c.get("searched"), c.get("business") and "Seller" or "B2B"),
        "created_at": created, "duration_s": rec.get("duration_s"), "turns": len(rec.get("transcript", [])),
        "languages": ["Hinglish"], "score": judge.get("overall"), "outcome": judge.get("outcome"),
        "audit": audit.get("verdict"), "lead": lead, "qualified": _qualified(rec),
        "handoff": any(e["kind"] in ("handoff", "whatsapp") for e in rec.get("events", [])),
        "latency_p50": int(statistics.median(lat)) if lat else None,
        "experiment": rec.get("experiment"),
        "providers": rec.get("providers"), "source": rec.get("source", "live"), "has_audio": (settings.calls_dir / rec.get("audio", "-")).exists(),
    }


@router.get("/calls")
async def calls(include_tests: bool = False):
    return [_summary(r, c) for r, c in _calls(include_tests) if len(r.get("transcript", [])) >= 2]


@router.get("/calls/{call_id}/audio")
async def call_audio(call_id: str):
    p = settings.calls_dir / f"{call_id}.wav"
    if not call_id.replace("-", "").isalnum() or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav")


@router.get("/analytics")
async def analytics():
    rows = [_summary(r, c) for r, c in _calls() if len(r.get("transcript", [])) >= 2]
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
async def leads_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["call_id", "created_at", "buyer", "product", "specs", "quantity", "unit", "city", "timeline", "purpose",
                "quantity_confirmed", "audit", "qa_score"])
    for rec, card in _calls():
        if rec.get("mode") != "buyer_qualification":
            continue
        s, c = rec.get("slots") or {}, rec.get("context") or {}
        q = s.get("quantity") if isinstance(s.get("quantity"), dict) else {}
        w.writerow([rec["call_id"], rec.get("created_at", ""), c.get("buyer_name", ""), s.get("product") or "",
                    json.dumps(s.get("specs") or {}, ensure_ascii=False), q.get("value", ""), q.get("unit", ""),
                    s.get("city") or "", s.get("timeline") or "", s.get("purpose") or "", s.get("confirmed_quantity"),
                    ((card or {}).get("audit") or {}).get("verdict", ""), ((card or {}).get("judge") or {}).get("overall", "")])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=indiamart_leads.csv"})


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
    }
