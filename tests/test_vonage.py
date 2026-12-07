"""Vonage phone transport: application JWT, NCCO, 20 ms binary frames, notify -> playout truth, clear, the REST call,
token refusal, and a whole phone call through /vonage/ws. No network."""
import asyncio
import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from app.telephony import vonage as vg
from app.telephony.twilio import check_token, make_token


@pytest.fixture(scope="module")
def keypair():
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    return pem, k.public_key()


class FakeWS:
    def __init__(self):
        self.text, self.binary = [], []

    async def send_text(self, t):
        self.text.append(json.loads(t))

    async def send_bytes(self, b):
        self.binary.append(b)


def test_app_jwt_is_rs256_with_vonage_claims(keypair, tmp_path):
    pem, pub = keypair
    t = vg.app_jwt("app-1", pem, now=1000, ttl_s=300)
    c = jwt.decode(t, pub, algorithms=["RS256"], options={"verify_exp": False})
    assert c["application_id"] == "app-1" and c["iat"] == 1000 and c["exp"] == 1300 and c["jti"]
    f = tmp_path / "private.key"                                  # a path works too, and an env-style one-line PEM
    f.write_text(pem)
    assert jwt.decode(vg.app_jwt("a", str(f)), pub, algorithms=["RS256"])["application_id"] == "a"
    assert jwt.decode(vg.app_jwt("a", pem.replace("\n", "\\n")), pub, algorithms=["RS256"])["application_id"] == "a"
    assert vg.secret(pem) == vg.secret(str(f)) and vg.secret(pem) != vg.secret("") and len(vg.secret(pem)) == 64


def test_ncco_connects_a_16k_websocket_with_our_headers():
    n = vg.stream_ncco("wss://h/vonage/ws", {"agent_id": "agt_1", "token": "1.x", "skip": None}, event_url="https://h/e")
    assert n == [{"action": "connect", "eventUrl": ["https://h/e"], "endpoint": [{
        "type": "websocket", "uri": "wss://h/vonage/ws", "content-type": "audio/l16;rate=16000",
        "headers": {"agent_id": "agt_1", "token": "1.x"}}]}]


def test_frames_notify_clear():
    async def run():
        ws, reports = FakeWS(), []

        async def report(d):
            reports.append(d)
        b = vg.VonageBridge(ws, "vonage", 24000, report=report)
        assert b.decode_audio(b"\x01\x00" * 320) == b"\x01\x00" * 320     # 16 kHz in = the session rate: untouched
        await b.send_json({"type": "seg", "gen": 1, "seg": 3})
        await b.send_audio(b"\x10\x00" * 24000)                          # 1 s at 24 kHz
        await asyncio.sleep(0.25)
        assert ws.binary and all(len(f) == vg.FRAME for f in ws.binary)   # 20 ms frames of 16 kHz PCM
        assert 15 <= len(ws.binary) <= 30                                 # paced (~0.3 s ahead), not the whole second
        notes = [m for m in ws.text if m.get("action") == "notify"]
        assert notes[0] == {"action": "notify", "payload": {"mark": "3:1:100:100"}}
        await b.on_event({"event": "websocket:notify", "payload": notes[0]["payload"]})
        assert reports[-1] == {"type": "playout", "seg": 3, "gen": 1, "played_ms": 100, "state": "playing", "audible_in_ms": -100}
        await b.send_json({"type": "clear", "gen": 2})
        assert ws.text[-1] == {"action": "clear"} and reports[-1]["state"] == "cleared"
        n = len(ws.binary)
        await asyncio.sleep(0.15)
        assert len(ws.binary) == n, "audio of the cut reply kept playing"
        await b.on_event({"event": "websocket:notify", "payload": notes[1]["payload"]})   # stale: older generation
        assert reports[-1]["state"] == "cleared"
        await b.on_event({"event": "websocket:dtmf", "digit": "5"})                        # ignored, no crash
        await b.close()
    asyncio.run(run())


def test_create_call_request(keypair):
    import httpx
    pem, pub = keypair

    async def real():
        got = {}

        def handler(req):
            got["url"], got["auth"], got["body"] = str(req.url), req.headers["authorization"], json.loads(req.content)
            return httpx.Response(201, json={"uuid": "u-1", "status": "started", "direction": "outbound"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as cl:
            r = await vg.create_call("app-1", pem, "+14155550100", "+919800000000", [{"action": "talk", "text": "x"}],
                                     event_url="https://h/vonage/event", client=cl)
        assert r["uuid"] == "u-1" and got["url"] == vg.API
        assert jwt.decode(got["auth"].split()[1], pub, algorithms=["RS256"])["application_id"] == "app-1"
        assert got["body"] == {"to": [{"type": "phone", "number": "919800000000"}], "from": {"type": "phone", "number": "14155550100"},
                               "ncco": [{"action": "talk", "text": "x"}], "event_url": ["https://h/vonage/event"]}

        def refuse(req):
            return httpx.Response(401, json={"type": "https://developer.vonage.com/api-errors#unauthorized",
                                             "title": "Unauthorized", "detail": "You did not provide correct credentials."})
        async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as cl:
            with pytest.raises(vg.TwilioError) as e:
                await vg.create_call("app-1", pem, "+1", "+91", [], client=cl)
        assert e.value.status == 401 and "correct credentials" in e.value.message
    asyncio.run(real())


def _vonage_on(monkeypatch, pem):
    from app.config import settings
    monkeypatch.setattr(settings, "vonage_application_id", "app-1")
    monkeypatch.setattr(settings, "vonage_private_key", pem)
    monkeypatch.setattr(settings, "vonage_from", "+14155550100")
    monkeypatch.setattr(settings, "public_url", "")
    monkeypatch.setattr(settings, "phone_provider", "")


def test_call_my_phone_with_vonage(monkeypatch, platform_env, keypair):
    pem, _ = keypair
    _vonage_on(monkeypatch, pem)
    seen = {}

    async def fake(app_id, key, from_, to, ncco, event_url=None, client=None):
        seen.update(to=to, ncco=ncco, event_url=event_url)
        return {"uuid": "u-9", "status": "started"}
    monkeypatch.setattr(vg, "create_call", fake)
    with TestClient(platform_env.app) as c:
        assert c.get("/api/modes").json()["phone"] == "vonage"
        h = {"host": "abc.pinggy.link"}
        r = c.post("/api/phone/call", json={"to": "98765 43210", "mode": "trainer"}, headers=h)
        assert r.status_code == 200 and r.json()["provider"] == "vonage" and r.json()["call_sid"] == "u-9"
        ep = seen["ncco"][0]["endpoint"][0]
        assert seen["to"] == "+919876543210" and ep["uri"] == "wss://abc.pinggy.link/vonage/ws"
        assert seen["event_url"] == "https://abc.pinggy.link/vonage/event"
        assert check_token(vg.secret(pem), ep["headers"]["agent_id"], ep["headers"]["token"])
        assert c.post("/vonage/event", json={"status": "answered", "uuid": "u-9"}).status_code == 200
        assert c.get("/vonage/answer?to=14155550100").status_code == 404          # inbound is off unless asked for


def test_vonage_phone_call_end_to_end(monkeypatch, platform_env, keypair):
    from app.platform import consumers
    pem, _ = keypair
    _vonage_on(monkeypatch, pem)
    monkeypatch.setattr(consumers, "postcall", lambda ev: asyncio.sleep(0))
    monkeypatch.setitem(consumers.CONSUMERS, "postcall", (consumers.postcall, 1))
    with TestClient(platform_env.app) as c:
        from app.platform.router import resolve_start
        aid = asyncio.run(resolve_start({"mode": "trainer", "scenario": "sunil_angry"}))["agent_id"]
        hello = {"event": "websocket:connected", "content-type": "audio/l16;rate=16000", "agent_id": aid, "mode": "trainer"}
        with c.websocket_connect("/vonage/ws") as w:                  # forged token: closed, no call
            w.send_text(json.dumps({**hello, "token": "9999999999.deadbeef"}))
            with pytest.raises(Exception):
                w.receive_bytes()
        with c.websocket_connect("/vonage/ws") as w:
            w.send_text(json.dumps({**hello, "token": make_token(vg.secret(pem), aid)}))
            for _ in range(60):
                w.send_bytes(b"\x00\x00" * 320)                      # 20 ms of caller silence
                time.sleep(0.02)
            first = w.receive()
            assert first.get("bytes") and len(first["bytes"]) == vg.FRAME   # the supplier's opening line, as line audio
            note = None
            while note is None:
                m = w.receive()
                if m.get("text") and json.loads(m["text"]).get("action") == "notify":
                    note = json.loads(m["text"])
            w.send_text(json.dumps({"event": "websocket:notify", "payload": note["payload"]}))   # Vonage: reached in playback
            time.sleep(0.1)
            run = next(iter(platform_env.LOCAL_WORKER.active.values()))
            seg = int(note["payload"]["mark"].split(":")[0])
            assert run.session.playout[seg]["played_ms"] == 100 and run.session.playout[seg].get("audible_t") is not None
