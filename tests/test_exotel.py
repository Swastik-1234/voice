"""Exotel phone transport: protocol, chunking, real-time pacing, barge-in (pause/clear), auth. No network."""
import asyncio
import base64
import json
import time

import numpy as np
from fastapi.testclient import TestClient

from app.telephony.exotel import LEAD_S, ExotelBridge, Resampler


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_text(self, t):
        self.sent.append((time.monotonic(), json.loads(t)))


def media(ws):
    return [m for _, m in ws.sent if m["event"] == "media"]


def test_resampler_is_continuous_and_band_limited():
    t = np.arange(24000) / 24000
    tone = (8000 * np.sin(2 * np.pi * 1000 * t)).astype(np.int16).tobytes()
    r, out = Resampler(24000, 8000), b""
    for i in range(0, len(tone), 2 * 1234):                       # odd chunk sizes
        out += r(tone[i:i + 2 * 1234])
    y = np.frombuffer(out, np.int16)[200:].astype(float)
    assert abs(len(out) // 2 - 8000) <= 2 and abs(np.sqrt((y ** 2).mean()) - 5657) < 60
    alias = (8000 * np.sin(2 * np.pi * 6000 * t)).astype(np.int16).tobytes()
    assert np.abs(np.frombuffer(Resampler(24000, 8000)(alias), np.int16)[200:]).max() < 100


def test_chunks_paced_and_aligned():
    async def run():
        ws = FakeWS()
        b = ExotelBridge(ws, 8000, "SID", 24000)
        await b.send_json({"type": "seg", "gen": 0, "seg": 1})
        await b.send_audio(b"\x01\x00" * 24000 * 2)               # 2 s of agent audio arrives at once
        await asyncio.sleep(0.5)
        sent = media(ws)
        sizes = [len(base64.b64decode(m["media"]["payload"])) for m in sent]
        assert all(s % 320 == 0 and s >= 3200 for s in sizes)
        assert all(m["stream_sid"] == "SID" for m in sent)
        secs = sum(sizes) / 2 / 8000
        assert 0.5 <= secs <= 0.5 + LEAD_S + 0.15                 # real time + lead, not all 2 s at once
        assert not [m for _, m in ws.sent if m["event"] == "mark"]   # marks are off by default (EXOTEL_MARKS=1)
        await b.close()
    asyncio.run(run())


def test_pause_stops_sending_and_clear_flushes():
    async def run():
        ws = FakeWS()
        b = ExotelBridge(ws, 8000, "SID", 24000)
        await b.send_json({"type": "seg", "gen": 0, "seg": 1})
        await b.send_audio(b"\x01\x00" * 24000 * 3)
        await asyncio.sleep(0.3)
        await b.send_json({"type": "pause"})                      # soft pause: caller may be interrupting
        n = len(media(ws))
        await asyncio.sleep(0.4)
        assert len(media(ws)) == n
        await b.send_json({"type": "clear", "gen": 1})            # confirmed interruption
        assert ws.sent[-1][1] == {"event": "clear", "stream_sid": "SID"} and not b.queue
        await b.close()
    asyncio.run(run())


def test_marks_tell_when_the_caller_heard_it():
    """Exotel echoes each mark once the audio before it has played: that is the at-ear time of a reply."""
    async def run():
        ws, reports = FakeWS(), []

        async def report(d):
            reports.append(d)
        b = ExotelBridge(ws, 16000, "SID", 24000, report=report, marks=True)
        await b.send_json({"type": "seg", "gen": 0, "seg": 7})
        await b.send_audio(b"\x01\x00" * 2400)                    # 0.1 s of agent audio: one padded 16 kHz chunk
        await asyncio.sleep(0.1)
        marks = [m for _, m in ws.sent if m.get("event") == "mark"]
        assert len(media(ws)) == 1 and len(base64.b64decode(media(ws)[0]["media"]["payload"])) == 3200
        assert marks == [{"event": "mark", "stream_sid": "SID", "mark": {"name": "7:0:100:100"}}]
        await b.on_mark(marks[0])
        assert reports[-1] == {"type": "playout", "seg": 7, "gen": 0, "played_ms": 100, "state": "done", "audible_in_ms": -100}
        await b.close()
    asyncio.run(run())


def test_phone_call_end_to_end(monkeypatch, platform_env):
    from app.config import settings
    from app.platform import consumers
    monkeypatch.setattr(settings, "exotel_auth", "u:p")
    monkeypatch.setattr(consumers, "postcall", lambda ev: asyncio.sleep(0))
    monkeypatch.setitem(consumers.CONSUMERS, "postcall", (consumers.postcall, 1))
    c = TestClient(platform_env.app).__enter__()
    try:                                                          # wrong credentials (and no token): refused on "start"
        with c.websocket_connect("/exotel/ws", headers={"Authorization": "Basic " + base64.b64encode(b"u:x").decode()}) as w:
            w.send_text(json.dumps({"event": "connected"}))
            w.send_text(json.dumps({"event": "start", "stream_sid": "S9", "start": {"call_sid": "C9", "custom_parameters": {}}}))
            w.receive_text()
        assert False, "should have been refused"
    except Exception:
        pass
    auth = {"Authorization": "Basic " + base64.b64encode(b"u:p").decode()}
    with c.websocket_connect("/exotel/ws?mode=trainer&scenario=sunil_angry", headers=auth) as w:
        w.send_text(json.dumps({"event": "connected"}))
        w.send_text(json.dumps({"event": "start", "stream_sid": "S1", "start": {
            "call_sid": "C1", "media_format": {"encoding": "base64", "sample_rate": 8000}, "custom_parameters": {}}}))
        silence = base64.b64encode(b"\x00\x00" * 800).decode()          # 100 ms at 8 kHz
        got = None
        for i in range(30):
            w.send_text(json.dumps({"event": "media", "media": {"chunk": i, "timestamp": i * 100, "payload": silence}}))
            time.sleep(0.05)
        got = json.loads(w.receive_text())                        # the supplier's opening line, as phone audio
        assert got["event"] == "media" and got["stream_sid"] == "S1"
        w.send_text(json.dumps({"event": "stop", "stop": {"call_sid": "C1", "reason": "callended"}}))
    c.__exit__(None, None, None)


def test_dynamic_voicebot_url_confirms_the_call_and_issues_a_one_call_token(monkeypatch, platform_env):
    import httpx

    from app.config import settings
    from app.platform import consumers
    monkeypatch.setattr(settings, "exotel_auth", "u:p")
    monkeypatch.setattr(settings, "exotel_sid", "acct1")
    monkeypatch.setattr(settings, "exotel_api_key", "k")
    monkeypatch.setattr(settings, "exotel_api_token", "t")
    monkeypatch.setattr(settings, "public_url", "")
    monkeypatch.setattr(consumers, "postcall", lambda ev: asyncio.sleep(0))
    monkeypatch.setitem(consumers.CONSUMERS, "postcall", (consumers.postcall, 1))
    real = {"CA-real"}
    asked = []

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, auth=None):
            asked.append((url, auth))
            return httpx.Response(200 if url.rsplit("/", 1)[1][:-5] in real else 404, json={})
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    c = TestClient(platform_env.app).__enter__()
    h = {"host": "abc.pinggy.link"}
    assert c.get("/exotel/voicebot?CallSid=CA-fake", headers=h).status_code == 403       # not a call on our account
    r = c.get("/exotel/voicebot?CallSid=CA-real&mode=trainer&scenario=sunil_angry", headers=h)
    assert r.status_code == 200 and asked[-1] == ("https://api.exotel.com/v1/Accounts/acct1/Calls/CA-real.json", ("k", "t"))
    url = r.json()["url"]
    assert url.startswith("wss://abc.pinggy.link/exotel/ws?call=CA-real&token=") and "sample-rate=16000" in url
    path = url.split("abc.pinggy.link", 1)[1]
    # what Exotel really does: it strips the query string and passes it on as start.custom_parameters
    from urllib.parse import parse_qsl, urlsplit
    custom = dict(parse_qsl(urlsplit(url).query))
    with c.websocket_connect("/exotel/ws") as w:
        w.send_text(json.dumps({"event": "connected"}))
        w.send_text(json.dumps({"event": "start", "stream_sid": "S0", "start": {
            "call_sid": "CA-real", "media_format": {"sample_rate": 8000}, "custom_parameters": custom}}))
        silence = base64.b64encode(b"\x00\x00" * 800).decode()
        for i in range(30):
            w.send_text(json.dumps({"event": "media", "media": {"payload": silence}}))
            time.sleep(0.05)
        assert json.loads(w.receive_text())["event"] == "media", "token in custom_parameters must open the call"
        w.send_text(json.dumps({"event": "stop"}))
    with c.websocket_connect("/exotel/ws") as w:                   # ...and only that call
        w.send_text(json.dumps({"event": "connected"}))
        w.send_text(json.dumps({"event": "start", "stream_sid": "S0", "start": {
            "call_sid": "CA-other", "media_format": {"sample_rate": 8000}, "custom_parameters": custom}}))
        try:
            w.receive_text()
            assert False, "token reused for another call"
        except Exception:
            pass
    start = {"event": "start", "stream_sid": "S1", "start": {"call_sid": "CA-other", "media_format": {"sample_rate": 8000}}}
    with c.websocket_connect(path) as w:                          # the token opens only its own call
        w.send_text(json.dumps({"event": "connected"}))
        w.send_text(json.dumps(start))
        try:
            w.receive_text()
            assert False, "token reused for another call"
        except Exception:
            pass
    start["start"]["call_sid"] = "CA-real"
    with c.websocket_connect(path) as w:                          # no password anywhere: the token is enough
        w.send_text(json.dumps({"event": "connected"}))
        w.send_text(json.dumps(start))
        silence = base64.b64encode(b"\x00\x00" * 800).decode()
        for i in range(30):
            w.send_text(json.dumps({"event": "media", "media": {"payload": silence}}))
            time.sleep(0.05)
        assert json.loads(w.receive_text())["event"] == "media"
        w.send_text(json.dumps({"event": "stop"}))
    try:                                                         # a forged token is refused
        with c.websocket_connect("/exotel/ws?call=CA-real&token=9999999999.00") as w:
            w.send_text(json.dumps({"event": "connected"}))
            w.send_text(json.dumps({"event": "start", "stream_sid": "S9", "start": {"call_sid": "CA-real", "custom_parameters": {}}}))
            w.receive_text()
        assert False
    except Exception:
        pass
    c.__exit__(None, None, None)


def test_call_my_phone_with_exotel_rings_the_caller_into_the_flow(monkeypatch, platform_env):
    import httpx

    from app.config import settings
    for k, v in {"exotel_auth": "u:p", "exotel_sid": "acct1", "exotel_api_key": "k", "exotel_api_token": "t",
                 "exotel_flow_id": "42", "exotel_caller_id": "09510000000", "phone_provider": "", "public_url": ""}.items():
        monkeypatch.setattr(settings, k, v)
    sent = {}

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, data=None, auth=None):
            sent.update(url=url, data=data, auth=auth)
            return httpx.Response(200, json={"Call": {"Sid": "CA-x", "Status": "in-progress"}})

        async def get(self, url, auth=None):                      # Exotel confirms the call is real
            return httpx.Response(200, json={})
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    with TestClient(platform_env.app) as c:
        assert c.get("/api/modes").json()["phone"] == "exotel"
        seller = next(m["id"] for m in c.get("/api/modes").json()["modes"]["seller_pitch"])
        r = c.post("/api/phone/call", json={"to": "98765 43210", "mode": "seller_pitch", "agent_id": seller},
                   headers={"host": "abc.pinggy.link"})
        assert r.status_code == 200 and r.json() == {"ok": True, "provider": "exotel", "call_sid": "CA-x", "status": "in-progress"}
        assert c.get("/api/phone/call/CA-x").json() == {"reached": False}     # rang, Exotel has not come to us yet
        # the flow's URL names Sunil, but this call was placed for the seller agent: the stream gets that agent
        v = c.get("/exotel/voicebot?mode=trainer&scenario=sunil_angry&CallSid=CA-x", headers={"host": "abc.pinggy.link"})
        from urllib.parse import parse_qs, urlsplit
        q = {k: x[0] for k, x in parse_qs(urlsplit(v.json()["url"]).query).items()}
        assert q["agent_id"] == seller and q["mode"] == "seller_pitch" and "scenario" not in q
        assert c.get("/api/phone/call/CA-x").json() == {"reached": True}      # the console shows "connected"
        # a call the console did not place (dialled in) keeps the flow's default
        v = c.get("/exotel/voicebot?mode=trainer&scenario=sunil_angry&CallSid=CA-y", headers={"host": "abc.pinggy.link"})
        q = {k: x[0] for k, x in parse_qs(urlsplit(v.json()["url"]).query).items()}
        assert q.get("scenario") == "sunil_angry" and "agent_id" not in q
        r = c.post("/api/phone/call", json={"to": "9876543210", "mode": "trainer"}, headers={"host": "localhost:8765"})
        assert r.status_code == 200, "the console on localhost can place Exotel calls (the flow has the public address)"
    assert sent["url"] == "https://api.exotel.com/v1/Accounts/acct1/Calls/connect.json" and sent["auth"] == ("k", "t")
    assert sent["data"] == {"From": "09876543210", "CallerId": "09510000000", "CallType": "trans",
                            "Url": "http://my.exotel.com/acct1/exoml/start_voice/42"}


def test_call_my_phone_network_error_is_a_clear_502(monkeypatch, platform_env):
    """Exotel unreachable (timeout / no internet) used to surface as a bare 500."""
    import httpx
    from app.config import settings
    for k, v in {"exotel_sid": "sid1", "exotel_api_key": "k", "exotel_api_token": "t", "exotel_flow_id": "1",
                 "exotel_caller_id": "0800", "exotel_auth": "u:p", "exotel_subdomain": "api.exotel.com"}.items():
        monkeypatch.setattr(settings, k, v)

    class Down:
        def __init__(self, *a, **k): ...
        async def __aenter__(self): return self
        async def __aexit__(self, *a): ...
        async def post(self, *a, **k): raise httpx.ConnectTimeout("timed out")
    monkeypatch.setattr(httpx, "AsyncClient", Down)
    with TestClient(platform_env.app) as c:
        r = c.post("/api/phone/call", json={"to": "9876543210", "mode": "trainer"})
        assert r.status_code == 502 and "internet connection" in r.json()["detail"]
