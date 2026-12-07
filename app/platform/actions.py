"""Tools: what a call DOES after it ends. Decided by code from the final call record, executed by a post-call consumer.

Why post-call and deterministic instead of model function-calling mid-call: a voice reply cannot wait for a CRM, and a
lead must not depend on the model remembering to call a function. The model's job is the conversation; its tags
([[HANDOFF]], [[WHATSAPP]], [[MEETING_BOOKED]]) and the lead form kept in code decide which tools run.

  create_lead     buyer call with product + quantity + city captured  -> event "lead.created"
  send_whatsapp   the agent offered WhatsApp                          -> event "whatsapp.requested" (+ drafted text)
  handoff         the caller wanted a human                           -> event "handoff.requested" (+ console alert)
  book_meeting    the seller agent got a meeting time                 -> event "meeting.booked"
  call_summary    every agent call, complete or not                  -> event "call.ended" (outcome + lead so far)

Delivery: POST to the business's webhook, body JSON, headers X-Asha-Event, X-Asha-Timestamp and
X-Asha-Signature = "sha256=" + HMAC-SHA256(secret, f"{timestamp}.{body}"). Three attempts with backoff. Without a
webhook the action is still recorded (status "recorded") and shown on the call page. Every run is a ToolRun row,
unique per (call, tool): a redelivered bus event never acts twice.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import socket
import time
from urllib.parse import urlsplit

from sqlalchemy import select

from app.platform import db

log = logging.getLogger("actions")
EVENTS = {"create_lead": "lead.created", "send_whatsapp": "whatsapp.requested", "handoff": "handoff.requested",
          "book_meeting": "meeting.booked", "call_summary": "call.ended"}
ATTEMPTS, BACKOFF_S, TIMEOUT_S = 3, (1.0, 4.0), 8.0


# ------------------------------------------------------------------ what to do
def lead_of(slots: dict) -> dict:
    return {k: slots.get(k) for k in ("product", "specs", "quantity", "city", "timeline", "purpose") if slots.get(k)}


def decide(rec: dict) -> list[tuple[str, dict]]:
    """(tool, data) for a finished call. Pure: the same record always yields the same actions."""
    if rec.get("source") == "simulator" or rec.get("mode") == "trainer":
        return []                                         # practice calls and simulations act on nothing
    slots, tags = rec.get("slots") or {}, {e.get("kind") for e in rec.get("events") or []}
    ctx = rec.get("context") or {}
    who = ctx.get("buyer_name") or ctx.get("seller_name") or ""
    out = []
    if rec.get("mode") == "buyer_qualification" and slots.get("product") and slots.get("quantity") and slots.get("city"):
        out.append(("create_lead", {"buyer": who, "lead": lead_of(slots),
                                    "quantity_confirmed": bool(slots.get("confirmed_quantity"))}))
    if "whatsapp" in tags:
        from app.analysis.followup import draft
        d = draft(rec) or {}
        out.append(("send_whatsapp", {"to": who, "text": d.get("text", ""), "ready": bool(d.get("ready_to_send"))}))
    if "handoff" in tags:
        last = next((t.get("text", "") for t in reversed(rec.get("transcript") or []) if t.get("role") == "user"), "")
        out.append(("handoff", {"who": who, "reason": "caller asked for a person or the agent could not help",
                                "last_caller_words": last[:300], "lead_so_far": lead_of(slots)}))
    # every agent call, complete or not: the CRM hears about calls that ended early too (with the lead so far)
    ended = next((e.get("reason") for e in rec.get("events") or [] if e.get("kind") == "call_ended"), "") or "ended"
    complete = any(t == "create_lead" for t, _ in out)
    out.append(("call_summary", {"who": who, "mode": rec.get("mode"), "end_reason": ended, "lead_complete": complete,
                                 "lead_so_far": lead_of(slots), "duration_s": rec.get("duration_s"),
                                 "turns": len(rec.get("transcript") or [])}))
    if "meeting_booked" in tags and rec.get("mode") == "seller_pitch":
        out.append(("book_meeting", {"who": who, "when": slots.get("next_step") or "", "package": slots.get("recommended_package")}))
    return out


# ------------------------------------------------------------------ webhook safety and signing
def check_url(url: str, allow_private: bool | None = None) -> str | None:
    """Why this webhook URL is refused, or None. Tenants choose the URL, so it must not reach our own network."""
    allow_private = os.getenv("ALLOW_PRIVATE_WEBHOOKS", "0") == "1" if allow_private is None else allow_private
    u = urlsplit(url or "")
    if u.scheme not in ("https", "http") or not u.hostname:
        return "the webhook must be an http(s) URL"
    if u.scheme != "https" and not allow_private:
        return "the webhook must use https"
    if allow_private:
        return None
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(u.hostname, u.port or 443, proto=socket.IPPROTO_TCP)}
    except socket.gaierror:
        return "the webhook host does not resolve"
    for a in addrs:
        ip = ipaddress.ip_address(a.split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return "the webhook points at a private or internal address"
    return None


def sign(secret: str, ts: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), ts.encode() + b"." + body, hashlib.sha256).hexdigest()


def verify(secret: str, ts: str, body: bytes, signature: str, now: float | None = None, max_age_s: int = 300) -> bool:
    """What a receiver does (documented for integrators; used by the tests)."""
    if abs((now or time.time()) - float(ts)) > max_age_s:
        return False
    return hmac.compare_digest(sign(secret, ts, body), signature)


async def deliver(integ: db.Integration | None, event: str, envelope: dict, client=None) -> tuple[str, int, str]:
    """(status, attempts, response) for one event."""
    if integ is None or not integ.webhook_url or (integ.events is not None and event not in integ.events):
        return "recorded", 0, "no webhook configured for this event"
    bad = check_url(integ.webhook_url)
    if bad:
        return "failed", 0, bad
    import httpx
    body = json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode()
    own = client is None
    client = client or httpx.AsyncClient(timeout=TIMEOUT_S, follow_redirects=False)
    last = ""
    try:
        for attempt in range(1, ATTEMPTS + 1):
            ts = str(int(time.time()))
            try:
                r = await client.post(integ.webhook_url, content=body, headers={
                    "Content-Type": "application/json", "X-Asha-Event": event, "X-Asha-Timestamp": ts,
                    "X-Asha-Signature": sign(integ.webhook_secret, ts, body), "User-Agent": "AshaVoice-Webhooks/1"})
                last = f"HTTP {r.status_code} {r.text[:200]}"
                if 200 <= r.status_code < 300:
                    return "delivered", attempt, last
                if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                    return "failed", attempt, last              # the receiver rejected it: retrying will not help
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:200]}"
            if attempt < ATTEMPTS:
                await asyncio.sleep(BACKOFF_S[min(attempt - 1, len(BACKOFF_S) - 1)])
        return "failed", ATTEMPTS, last
    finally:
        if own:
            await client.aclose()


# ------------------------------------------------------------------ the consumer
async def run_for_call(rec: dict, client=None) -> list[dict]:
    from app.platform.agents import DEFAULT_BUSINESS
    biz = rec.get("business_id") or DEFAULT_BUSINESS[0]
    todo = decide(rec)
    if not todo:
        return []
    async with db.session() as s:
        integ = await s.get(db.Integration, biz)
        done = {t.tool for t in (await s.execute(select(db.ToolRun).where(db.ToolRun.call_id == rec["call_id"]))).scalars()}
    out = []
    for tool, data in todo:
        if tool in done:
            continue                                          # redelivered event: this action already ran
        event = EVENTS[tool]
        envelope = {"event": event, "call_id": rec["call_id"], "agent_id": rec.get("agent_id"),
                    "agent_version": rec.get("agent_version"), "business_id": biz, "channel": rec.get("source"),
                    "occurred_at": rec.get("created_at"), "data": data}
        status, attempts, resp = await deliver(integ, event, envelope, client=client)
        run = {"tool": tool, "event": event, "status": status, "attempts": attempts, "response": resp, "data": data}
        out.append(run)
        async with db.session() as s:
            s.add(db.ToolRun(call_id=rec["call_id"], business_id=biz, tool=tool, status=status, attempts=attempts,
                             payload=envelope, response=resp[:2000]))
            try:
                await s.commit()
            except Exception:                                 # a parallel redelivery won the race: fine
                await s.rollback()
        if tool == "handoff" or status == "failed":
            from app.platform.consumers import _alert
            await _alert("handoff_requested" if tool == "handoff" else "action_failed",
                         "warn" if tool == "handoff" else "crit", rec["call_id"],
                         f"{event}: {status}" + (f" ({resp[:200]})" if status == "failed" else ""))
        log.info("call %s: %s -> %s", rec["call_id"], event, status)
    return out


async def consumer(ev: dict):
    if ev.get("type") != "call.ended" or not ev.get("record_key"):
        return
    from app.platform.blobs import blobs
    raw = await blobs().get(ev["record_key"])
    if raw:
        await run_for_call(json.loads(raw))
