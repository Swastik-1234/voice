"""Exotel phone transport: protocol, chunking, real-time pacing, barge-in (pause/clear), auth. No network."""
import asyncio
import base64
import json
import time

import numpy as np
from fastapi.testclient import TestClient

from app.telephony.exotel import LEAD_S, ExotelBridge, Resampler
from tests.fakes import FakeLLM, FakeTTS


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_text(self, t):
        self.sent.append((time.monotonic(), json.loads(t)))


def media(ws):
    return [m for _, m in ws.sent if m["event"] == "media"]


def test_resampler_is_continuous_and_band_limited():
    sr, t = 24000, np.arange(24000) / 24000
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
        await b.send_audio(b"\x01\x00" * 24000 * 2)               # 2 s of agent audio arrives at once
        await asyncio.sleep(0.5)
        sent = media(ws)
        sizes = [len(base64.b64decode(m["media"]["payload"])) for m in sent]
        assert all(s % 320 == 0 and s >= 3200 for s in sizes)
        assert all(m["stream_sid"] == "SID" for m in sent)
        secs = sum(sizes) / 2 / 8000
        assert 0.5 <= secs <= 0.5 + LEAD_S + 0.15                 # real time + lead, not all 2 s at once
        await b.close()
    asyncio.run(run())


def test_pause_stops_sending_and_clear_flushes():
    async def run():
        ws = FakeWS()
        b = ExotelBridge(ws, 8000, "SID", 24000)
        await b.send_audio(b"\x01\x00" * 24000 * 3)
        await asyncio.sleep(0.3)
        await b.send_json({"type": "pause"})                      # soft pause: caller may be interrupting
        n = len(media(ws))
        await asyncio.sleep(0.4)
        assert len(media(ws)) == n
        await b.send_json({"type": "clear"})                      # confirmed interruption
        assert ws.sent[-1][1] == {"event": "clear", "stream_sid": "SID"} and not b.buf
        await b.close()
    asyncio.run(run())


def test_phone_call_end_to_end(monkeypatch, tmp_path):
    from app import server
    from app.config import settings
    from tests.fakes import FakeSTT
    monkeypatch.setattr(settings, "exotel_auth", "u:p")
    monkeypatch.setattr(settings, "calls_dir", tmp_path)          # never write test calls into data/calls
    monkeypatch.setattr(settings, "access_code", "")
    monkeypatch.setattr(server, "make_tts", FakeTTS)
    monkeypatch.setattr(server, "make_llm", lambda: FakeLLM())
    monkeypatch.setattr(server, "make_state_llm", lambda: None)
    monkeypatch.setattr(server, "make_stt_factory", lambda: (lambda cb, keyterms=None: FakeSTT(cb)))
    monkeypatch.setattr(server, "post_call", lambda rec, send: asyncio.sleep(0))
    c = TestClient(server.app)
    try:                                                          # wrong credentials: refused
        with c.websocket_connect("/exotel/ws", headers={"Authorization": "Basic " + base64.b64encode(b"u:x").decode()}) as w:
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
