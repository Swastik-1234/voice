"""Call record (+ scorecard) -> the summary columns of a Call row. Shared by the DB consumer and the backfill."""
from __future__ import annotations

import statistics
from datetime import datetime

MODE_LABEL = {"buyer_qualification": "Buyer qualification", "seller_pitch": "Seller pitch", "trainer": "Sales training"}
INDUSTRY = {"PVC Pipe": "Pipes & Fittings", "Industrial Sewing Machine": "Industrial Machinery", "Cotton Fabric": "Textiles",
            "Capacitor": "Electrical", "Solar Panel": "Solar"}


def qualified(rec: dict) -> bool | None:
    if rec.get("mode") != "buyer_qualification":
        return None
    s = rec.get("slots") or {}
    return bool(s.get("product") and isinstance(s.get("quantity"), dict) and s["quantity"].get("value") and s.get("city"))


def started_at(rec: dict) -> float:
    cid = rec.get("call_id", "")
    try:
        return datetime.strptime(cid[:15], "%Y%m%d-%H%M%S").timestamp()
    except ValueError:
        try:
            return datetime.fromisoformat(rec["created_at"]).timestamp() - float(rec.get("duration_s") or 0)
        except Exception:
            return 0.0


def columns(rec: dict, card: dict | None = None) -> dict:
    s, c = rec.get("slots") or {}, rec.get("context") or {}
    judge = (card or {}).get("judge") or {}
    audit = (card or {}).get("audit") or {}
    q = s.get("quantity") if isinstance(s.get("quantity"), dict) else {}
    lead = " · ".join(str(x) for x in [s.get("product"), f"{q.get('value'):g} {q.get('unit') or ''}".strip()
                                         if isinstance(q.get("value"), (int, float)) else None, s.get("city")] if x)
    lat = [m["voice_to_voice_ms"] for m in rec.get("metrics", []) if m.get("voice_to_voice_ms") and not m.get("overlap")]
    t0 = started_at(rec)
    return {
        "mode": rec.get("mode") or "", "title": rec.get("title") or "",
        "who": c.get("buyer_name") or c.get("seller_name") or c.get("name") or "",
        "industry": INDUSTRY.get(c.get("searched"), c.get("business") and "Seller" or "B2B"),
        "source": rec.get("source", "live"), "channel": "phone" if rec.get("source") == "phone" else "web",
        "started_at": t0, "duration_s": rec.get("duration_s"),
        "ended_at": t0 + float(rec.get("duration_s") or 0) if t0 else None,
        "turns": len(rec.get("transcript", [])),
        "score": judge.get("overall") if isinstance(judge.get("overall"), (int, float)) else None,
        "outcome": judge.get("outcome") or (s.get("outcome") if s.get("outcome") not in (None, "ongoing") else "") or "",
        "audit_verdict": audit.get("verdict") or "", "lead": lead, "qualified": qualified(rec),
        "handoff": any(e.get("kind") in ("handoff", "whatsapp") for e in rec.get("events", [])),
        "latency_p50_ms": int(statistics.median(lat)) if lat else None,
        "experiment": rec.get("experiment"), "providers": rec.get("providers"), "slots": s,
        "agent_id": rec.get("agent_id"), "agent_version": rec.get("agent_version"), "business_id": rec.get("business_id"),
    }
