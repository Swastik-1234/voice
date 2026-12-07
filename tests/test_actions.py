"""Tools after a call: which actions a finished call triggers, signed webhook delivery with retries, SSRF guard,
idempotency on redelivery, and the integration settings API."""
import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from app.platform import actions, db


def _rec(**kw):
    rec = {"call_id": "20261207-100000-aaaaaa", "mode": "buyer_qualification", "source": "phone", "business_id": "biz_indiamart",
           "agent_id": "agt_buyer_pvc_pipe", "agent_version": 1, "created_at": "2026-12-07T10:00:00",
           "context": {"buyer_name": "Suresh ji", "city": "Indore"},
           "slots": {"product": "PVC Pipe", "quantity": {"value": 2500, "unit": "meter"}, "city": "Indore",
                     "timeline": "next week", "confirmed_quantity": True},
           "events": [], "transcript": [{"role": "user", "text": "insaan se baat karao"}]}
    rec.update(kw)
    return rec


def test_decide_is_deterministic_per_call():
    assert [t for t, _ in actions.decide(_rec())] == ["create_lead", "call_summary"]
    lead = dict(actions.decide(_rec()))["create_lead"]
    assert lead["lead"]["quantity"] == {"value": 2500, "unit": "meter"} and lead["quantity_confirmed"]
    both = _rec(events=[{"kind": "whatsapp"}, {"kind": "handoff"}])
    assert [t for t, _ in actions.decide(both)] == ["create_lead", "send_whatsapp", "handoff", "call_summary"]
    assert "Suresh" in dict(actions.decide(both))["send_whatsapp"]["text"]
    partial = dict(actions.decide(_rec(slots={"product": "PVC Pipe"})))                   # incomplete: no lead, a summary
    assert list(partial) == ["call_summary"] and partial["call_summary"]["lead_complete"] is False
    assert partial["call_summary"]["lead_so_far"] == {"product": "PVC Pipe"}
    assert actions.decide(_rec(source="simulator")) == [] and actions.decide(_rec(mode="trainer")) == []
    seller = _rec(mode="seller_pitch", slots={"next_step": "Monday 11 am", "recommended_package": "Basic"},
                  events=[{"kind": "meeting_booked"}])
    assert actions.decide(seller)[-1] == ("book_meeting", {"who": "Suresh ji", "when": "Monday 11 am", "package": "Basic"})


def test_signing_and_ssrf_guard():
    body = b'{"a":1}'
    sig = actions.sign("whsec_x", "1000", body)
    assert actions.verify("whsec_x", "1000", body, sig, now=1100)
    assert not actions.verify("whsec_x", "1000", body + b" ", sig, now=1100)               # tampered
    assert not actions.verify("whsec_x", "1000", body, sig, now=2000)                      # replayed later
    for bad in ("http://example.com/hook", "https://127.0.0.1/hook", "https://10.0.0.5/x", "https://169.254.169.254/x",
                "https://localhost/x", "ftp://x"):
        assert actions.check_url(bad, allow_private=False), bad
    assert actions.check_url("http://localhost:9000/x", allow_private=True) is None


def test_delivery_retries_then_records_and_never_runs_twice(platform_env, monkeypatch):
    monkeypatch.setattr(actions, "BACKOFF_S", (0.0, 0.0))
    monkeypatch.setattr(actions, "check_url", lambda url, allow_private=None: None)            # no DNS in tests
    seen = []

    def handler(req):
        seen.append(req)
        if len(seen) == 1:
            return httpx.Response(503, text="busy")                                      # first attempt fails
        return httpx.Response(200, json={"ok": True})

    async def run():
        await db.init_db()
        async with db.session() as s:
            s.add(db.Integration(business_id="biz_indiamart", webhook_url="https://crm.example.com/hook",
                                 webhook_secret="whsec_test", events=None))
            await s.commit()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as cl:
            out = await actions.run_for_call(_rec(events=[{"kind": "handoff"}]), client=cl)
            again = await actions.run_for_call(_rec(events=[{"kind": "handoff"}]), client=cl)   # bus redelivery
        return out, again
    out, again = asyncio.run(run())
    assert [(r["tool"], r["status"]) for r in out] == [("create_lead", "delivered"), ("handoff", "delivered"),
                                                        ("call_summary", "delivered")]
    assert out[0]["attempts"] == 2 and again == [] and len(seen) == 4                     # retried once; no re-send
    req = seen[1]
    assert req.headers["x-asha-event"] == "lead.created"
    assert actions.verify("whsec_test", req.headers["x-asha-timestamp"], req.content, req.headers["x-asha-signature"])
    assert json.loads(req.content)["data"]["lead"]["product"] == "PVC Pipe"


def test_without_a_webhook_actions_are_recorded_and_shown(platform_env):
    from app.platform import blobs
    rec = _rec()
    with TestClient(platform_env.app) as c:
        async def seed():
            await blobs.blobs().put(f"calls/{rec['call_id']}.json", json.dumps(rec).encode())
            async with db.session() as s:
                s.add(db.Call(id=rec["call_id"], business_id="biz_indiamart", mode=rec["mode"], status="ended", turns=4,
                              record_key=f"calls/{rec['call_id']}.json"))
                await s.commit()
            await actions.consumer({"type": "call.ended", "call_id": rec["call_id"], "record_key": f"calls/{rec['call_id']}.json"})
        asyncio.run(seed())
        got = c.get(f"/api/calls/{rec['call_id']}/actions").json()
        assert [(a["tool"], a["status"]) for a in got] == [("create_lead", "recorded"), ("call_summary", "recorded")]


def test_integration_settings_api(platform_env, monkeypatch):
    monkeypatch.setattr(actions, "check_url", lambda url, allow_private=None: None if url.startswith("https://") else "the webhook must use https")
    with TestClient(platform_env.app) as c:
        assert c.put("/api/integrations", json={"webhook_url": "http://crm.example.com"}).status_code == 422
        r = c.put("/api/integrations", json={"webhook_url": "https://crm.example.com/hook", "events": ["lead.created"]}).json()
        assert r["secret"].startswith("whsec_") and r["events"] == ["lead.created"]
        again = c.put("/api/integrations", json={"webhook_url": "https://crm.example.com/hook2"}).json()
        assert again["secret"] is None and again["has_secret"]                            # shown once, kept
        assert c.put("/api/integrations", json={"webhook_url": "https://x.example.com", "events": ["nope"]}).status_code == 422
        assert c.get("/api/integrations").json()["webhook_url"] == "https://crm.example.com/hook2"
