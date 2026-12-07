"""Twilio phone transport: mu-law, signed stream tokens, webhook signatures, marks -> playout truth, barge-in clear,
the "Call my phone" REST call (TwiML checked), and a whole phone call through /twilio/ws. No network."""
import asyncio
import base64
import json
import time

import numpy as np
from fastapi.testclient import TestClient

from app.telephony import twilio as tw


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_text(self, t):
        self.sent.append((time.monotonic(), json.loads(t)))


def test_ulaw_round_trip_matches_g711():
    x = (np.sin(np.linspace(0, 60, 8000)) * np.linspace(10, 32000, 8000)).astype(np.int16)
    enc = tw.ulaw_encode(x.tobytes())
    assert len(enc) == len(x)
    y = np.frombuffer(tw.ulaw_decode(enc), np.int16).astype(float)
    err = np.abs(y - x) / np.maximum(np.abs(x), 64)
    assert err.max() < 0.07                                     # 8-bit log companding: a few % of the sample
    assert tw.ulaw_encode(np.int16([0]).tobytes()) == b"\xff"   # G.711 silence
    assert tw.ulaw_encode(np.int16([-32768, 32767]).tobytes()) == b"\x00\x80"
    assert np.frombuffer(tw.ulaw_decode(b"\x80\x00"), np.int16).tolist() == [32124, -32124]


def test_stream_token():
    t = tw.make_token("secret", "agt_1", now=1000)
    assert tw.check_token("secret", "agt_1", t, now=1001)
    assert not tw.check_token("secret", "agt_2", t, now=1001)        # bound to the agent
    assert not tw.check_token("other", "agt_1", t, now=1001)
    assert not tw.check_token("secret", "agt_1", t, now=1000 + tw.TOKEN_TTL_S + 1)   # expired
    assert not tw.check_token("", "agt_1", t, now=1001) and not tw.check_token("secret", "agt_1", "", now=1001)


def test_webhook_signature_matches_twilio_reference():
    # expected signature computed by the official twilio SDK (RequestValidator.compute_signature)
    url = "https://example.com/myapp.php?foo=1&bar=2"
    params = {"CallSid": "CA1234567890ABCDE", "Caller": "+12349013030", "Digits": "1234", "From": "+12349013030",
              "To": "+18005551212"}
    assert tw.valid_signature("12345", url, params, "vNe7KK2kJwCsxc9K3OLkkKB3qqI=")
    assert not tw.valid_signature("12345", url, {**params, "Digits": "1235"}, "vNe7KK2kJwCsxc9K3OLkkKB3qqI=")


def test_twiml_escapes_parameters():
    x = tw.stream_twiml("wss://h/twilio/ws", {"agent_id": 'a"<b', "token": "1.x"})
    assert x.startswith('<?xml') and '<Stream url="wss://h/twilio/ws">' in x
    import xml.etree.ElementTree as ET
    ps = {p.get("name"): p.get("value") for p in ET.fromstring(x.split("?>", 1)[1]).iter("Parameter")}
    assert ps == {"agent_id": 'a"<b', "token": "1.x"} and "<Connect>" in x


def test_marks_become_playout_reports_and_clear_reports_heard():
    async def run():
        ws, reports = FakeWS(), []

        async def report(d):
            reports.append(d)
        b = tw.TwilioBridge(ws, "MZ1", 24000, report=report)
        await b.send_json({"type": "seg", "gen": 1, "seg": 5, "kind": "reply"})
        await b.send_audio(b"\x10\x00" * 24000)               # 1 s of agent audio at 24 kHz
        await asyncio.sleep(0.25)
        out = [m for _, m in ws.sent]
        media = [m for m in out if m["event"] == "media"]
        marks = [m for m in out if m["event"] == "mark"]
        assert media and len(media) == len(marks) and all(m["streamSid"] == "MZ1" for m in out)
        assert len(base64.b64decode(media[0]["media"]["payload"])) == 800    # 100 ms of 8 kHz mu-law
        assert 3 <= len(media) <= 6                           # paced: only LEAD_S ahead, not the whole second
        assert marks[0]["mark"]["name"] == "5:1:100:100"
        # Twilio echoes the first two marks: played audio
        await b.on_mark({"event": "mark", "mark": {"name": marks[0]["mark"]["name"]}})
        await b.on_mark({"event": "mark", "mark": {"name": marks[1]["mark"]["name"]}})
        assert reports[0] == {"type": "playout", "seg": 5, "gen": 1, "played_ms": 100, "state": "playing", "audible_in_ms": -100}
        assert reports[1]["played_ms"] == 200 and "audible_in_ms" not in reports[1]
        # barge-in: clear goes to Twilio, the queue is dropped, and what was heard is reported
        await b.send_json({"type": "clear", "gen": 2})
        assert ws.sent[-1][1] == {"event": "clear", "streamSid": "MZ1"}
        cleared = reports[-1]
        assert cleared["state"] == "cleared" and cleared["seg"] == 5 and 200 <= cleared["played_ms"] <= 300
        n = len(ws.sent)
        await b.on_mark({"event": "mark", "mark": {"name": marks[2]["mark"]["name"]}})   # flushed by the clear
        assert reports[-1] is cleared
        await asyncio.sleep(0.2)
        assert not [m for _, m in ws.sent[n:] if m["event"] == "media"], "audio of the cut reply kept playing"
        assert b.drained()
        # the next reply plays, and its last mark says "done"
        await b.send_json({"type": "seg", "gen": 2, "seg": 6, "kind": "reply"})
        await b.send_audio(b"\x10\x00" * 2400)                # 100 ms
        await asyncio.sleep(0.1)
        last = [m for _, m in ws.sent if m["event"] == "mark"][-1]
        assert last["mark"]["name"].startswith("6:2:")
        await b.on_mark(last)
        assert reports[-1]["state"] == "done" and reports[-1]["seg"] == 6
        await b.close()
    asyncio.run(run())


def test_pause_holds_audio():
    async def run():
        ws = FakeWS()
        b = tw.TwilioBridge(ws, "MZ1", 24000)
        await b.send_json({"type": "seg", "gen": 0, "seg": 1})
        await b.send_json({"type": "pause"})
        await b.send_audio(b"\x10\x00" * 24000)
        await asyncio.sleep(0.15)
        assert not ws.sent
        await b.send_json({"type": "resume"})
        await asyncio.sleep(0.1)
        assert ws.sent
        await b.close()
    asyncio.run(run())


def _twilio_on(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "twilio_account_sid", "AC123")
    monkeypatch.setattr(settings, "twilio_auth_token", "tok")
    monkeypatch.setattr(settings, "twilio_from", "+15005550006")
    monkeypatch.setattr(settings, "public_url", "")
    monkeypatch.setattr(settings, "vonage_application_id", "")
    monkeypatch.setattr(settings, "phone_provider", "")


def test_call_my_phone_places_call_with_signed_stream(monkeypatch, platform_env):
    import httpx
    _twilio_on(monkeypatch)
    seen, real_create = {}, tw.create_call

    async def fake_create(sid, token, from_, to, twiml=None, url=None, client=None, api_base=None):
        seen.update(sid=sid, from_=from_, to=to, url=url)
        return {"sid": "CA1", "status": "queued"}
    monkeypatch.setattr(tw, "create_call", fake_create)
    with TestClient(platform_env.app) as c:
        assert c.get("/api/modes").json()["phone"] == "twilio"
        r = c.post("/api/twilio/call", json={"to": "98765 43210", "mode": "trainer"}, headers={"host": "localhost:8765"})
        assert r.status_code == 400 and "localhost" in r.json()["detail"]        # Twilio cannot reach localhost
        h = {"host": "abc.pinggy.link", "x-forwarded-proto": "https"}
        assert c.post("/api/twilio/call", json={"to": "12345"}, headers=h).status_code == 400
        r = c.post("/api/twilio/call", json={"to": "98765 43210", "mode": "trainer"}, headers=h)
        assert r.status_code == 200 and r.json()["call_sid"] == "CA1"
        assert seen["to"] == "+919876543210" and seen["from_"] == "+15005550006"
        # trial accounts refuse inline TwiML: Twilio fetches it from our URL, which carries the signed token
        from urllib.parse import parse_qs, urlsplit
        u = urlsplit(seen["url"])
        assert (u.scheme, u.netloc, u.path) == ("https", "abc.pinggy.link", "/twilio/twiml")
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        assert tw.check_token("tok", q["agent_id"], q["token"])
        x = c.post(f"/twilio/twiml?{u.query}", headers=h)
        assert x.status_code == 200 and '<Stream url="wss://abc.pinggy.link/twilio/ws">' in x.text
        assert f'name="token" value="{q["token"]}"' in x.text and f'name="agent_id" value="{q["agent_id"]}"' in x.text
        bad = u.query.replace(q["token"], q["token"][:-1] + ("0" if q["token"][-1] != "0" else "1"))
        assert c.post(f"/twilio/twiml?{bad}", headers=h).status_code == 403

        # Twilio refuses an unverified number on a trial account: the hint says what to do
        async def refuse(*a, **k):
            raise tw.TwilioError(400, "The number is unverified.", 21608)
        monkeypatch.setattr(tw, "create_call", refuse)
        r = c.post("/api/twilio/call", json={"to": "+919876543210"}, headers=h)
        assert r.status_code == 502 and "Verified Caller IDs" in r.json()["detail"]

    # the real REST request: form fields and basic auth
    async def real():
        got = {}

        def handler(req):
            got["url"], got["auth"], got["body"] = str(req.url), req.headers["authorization"], req.content.decode()
            return httpx.Response(201, json={"sid": "CA9", "status": "queued"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as cl:
            res = await real_create("AC1", "tk", "+1500", "+9198", "<Response/>", client=cl)
            assert "To=%2B9198" in got["body"] and "Twiml=%3CResponse%2F%3E" in got["body"]
            await real_create("AC1", "tk", "+1500", "+9198", url="https://h/twilio/twiml?a=1", client=cl)
            assert "Url=https%3A%2F%2Fh%2Ftwilio%2Ftwiml%3Fa%3D1" in got["body"] and "Twiml" not in got["body"]
        assert res["sid"] == "CA9" and got["url"].endswith("/Accounts/AC1/Calls.json")
        assert got["auth"] == "Basic " + base64.b64encode(b"AC1:tk").decode()
    asyncio.run(real())


def test_inbound_webhook_needs_twilio_signature(monkeypatch, platform_env):
    _twilio_on(monkeypatch)
    monkeypatch.setattr(platform_env.settings, "public_url", "https://pub.example")
    form = {"CallSid": "CA1", "From": "+919800000000", "To": "+15005550006"}
    with TestClient(platform_env.app) as c:
        assert c.post("/twilio/voice", data=form, headers={"x-twilio-signature": "nope"}).status_code == 403
        sig = base64.b64encode(__import__("hmac").new(b"tok", ("https://pub.example/twilio/voice" + "".join(
            k + form[k] for k in sorted(form))).encode(), "sha1").digest()).decode()
        r = c.post("/twilio/voice", data=form, headers={"x-twilio-signature": sig})
        assert r.status_code == 200 and '<Stream url="wss://pub.example/twilio/ws">' in r.text and 'name="token"' in r.text


def test_phone_call_end_to_end(monkeypatch, platform_env):
    from app.platform import consumers
    _twilio_on(monkeypatch)
    monkeypatch.setattr(consumers, "postcall", lambda ev: asyncio.sleep(0))
    monkeypatch.setitem(consumers.CONSUMERS, "postcall", (consumers.postcall, 1))
    with TestClient(platform_env.app) as c:
        from app.platform.router import resolve_start
        aid = asyncio.run(resolve_start({"mode": "trainer", "scenario": "sunil_angry"}))["agent_id"]

        def start(token):
            return json.dumps({"event": "start", "sequenceNumber": "1", "streamSid": "MZ9", "start": {
                "streamSid": "MZ9", "callSid": "CA9", "accountSid": "AC123", "tracks": ["inbound"],
                "customParameters": {"agent_id": aid, "mode": "trainer", "token": token},
                "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}}})
        with c.websocket_connect("/twilio/ws") as w:             # a forged token: the stream is closed, no call
            w.send_text(json.dumps({"event": "connected", "protocol": "Call", "version": "1.0.0"}))
            w.send_text(start("9999999999.deadbeef"))
            try:
                w.receive_text()
                assert False, "forged token accepted"
            except Exception:
                pass
        with c.websocket_connect("/twilio/ws") as w:
            w.send_text(json.dumps({"event": "connected", "protocol": "Call", "version": "1.0.0"}))
            w.send_text(start(tw.make_token("tok", aid)))
            silence = base64.b64encode(b"\xff" * 160).decode()  # 20 ms of mu-law silence, as Twilio sends
            for i in range(60):
                w.send_text(json.dumps({"event": "media", "streamSid": "MZ9", "media": {
                    "track": "inbound", "chunk": str(i), "timestamp": str(i * 20), "payload": silence}}))
                time.sleep(0.02)
            got = json.loads(w.receive_text())                    # the supplier's opening line, as phone audio
            assert got["event"] == "media" and got["streamSid"] == "MZ9"
            mark = json.loads(w.receive_text())
            assert mark["event"] == "mark"
            w.send_text(json.dumps({"event": "mark", "streamSid": "MZ9", "mark": mark["mark"]}))   # Twilio echoes it
            run = next(iter(platform_env.LOCAL_WORKER.active.values()))
            time.sleep(0.1)
            seg = int(mark["mark"]["name"].split(":")[0])
            assert run.session.playout[seg]["played_ms"] == 100 and run.session.playout[seg].get("audible_t") is not None
            w.send_text(json.dumps({"event": "stop", "streamSid": "MZ9", "stop": {"callSid": "CA9"}}))


def test_signalwire_uses_twilio_protocol_on_its_own_host(monkeypatch, platform_env):
    from app.config import settings
    _twilio_on(monkeypatch)
    monkeypatch.setattr(settings, "twilio_account_sid", "")                 # only SignalWire configured
    monkeypatch.setattr(settings, "signalwire_space", "demo.signalwire.com")
    monkeypatch.setattr(settings, "signalwire_project_id", "proj-1")
    monkeypatch.setattr(settings, "signalwire_token", "PTsecret")
    monkeypatch.setattr(settings, "signalwire_from", "+12025550100")
    seen = {}

    async def fake_create(sid, token, from_, to, twiml=None, url=None, client=None, api_base=None):
        seen.update(sid=sid, token=token, from_=from_, url=url, api=api_base)
        return {"sid": "sw-1", "status": "queued"}
    monkeypatch.setattr(tw, "create_call", fake_create)
    with TestClient(platform_env.app) as c:
        assert c.get("/api/modes").json()["phone"] == "signalwire"
        h = {"host": "abc.pinggy.link"}
        r = c.post("/api/phone/call", json={"to": "+919876543210"}, headers=h)
        assert r.status_code == 200 and r.json()["provider"] == "signalwire"
        assert seen["api"] == "https://demo.signalwire.com/api/laml/2010-04-01" and seen["sid"] == "proj-1"
        assert seen["token"] == "PTsecret" and seen["from_"] == "+12025550100"
        q = seen["url"].split("?", 1)[1]
        x = c.post(f"/twilio/twiml?{q}", headers=h)                           # signed with the SignalWire token
        assert x.status_code == 200 and "wss://abc.pinggy.link/twilio/ws" in x.text
