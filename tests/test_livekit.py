"""LiveKit (WebRTC) calls: the session endpoint (token scope, roles, tenants) and the agent-side bridge (barge-in,
UI messages on the data channel, real-time audio frames). No LiveKit server needed."""
import asyncio
import json

import jwt
from fastapi.testclient import TestClient

from app.telephony import livekit_rtc as L


def _on(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "livekit_url", "ws://lk:7880")
    monkeypatch.setattr(settings, "livekit_api_key", "key1")
    monkeypatch.setattr(settings, "livekit_api_secret", "secret-for-tests-0123456789abcdef")


def test_session_endpoint_issues_a_room_scoped_token_and_starts_the_agent(monkeypatch, platform_env):
    _on(monkeypatch)
    started = []

    async def fake_run(worker, url, token, start, caller, max_wait_s=30.0, prewarm=False):
        started.append((url, jwt.decode(token, options={"verify_signature": False}), start, caller, prewarm))
    monkeypatch.setattr(L, "run_agent", fake_run)
    with TestClient(platform_env.app) as c:
        assert c.get("/api/modes").json()["livekit"] is True
        r = c.post("/api/livekit/session", json={"mode": "trainer", "scenario": "sunil_angry"}).json()
        claims = jwt.decode(r["token"], "secret-for-tests-0123456789abcdef", algorithms=["HS256"])
        assert claims["video"]["room"] == r["room"] and claims["video"]["roomJoin"] and claims["sub"] == r["identity"]
        assert claims["exp"] - claims["nbf"] <= 900                                        # 15 minutes
        url, agent, start, caller, prewarm = started[0]
        assert prewarm is False
        w = c.post("/api/livekit/session", json={"mode": "trainer", "scenario": "sunil_angry", "prewarm": True}).json()
        assert w["prewarm"] is True and started[-1][4] is True                     # joins now, starts on "begin"
        assert agent["video"]["room"] == r["room"] and agent["sub"] == "asha" and caller == r["identity"]
        assert start["agent_id"] == "agt_sunil_angry" and url == "ws://lk:7880"
        assert c.post("/api/livekit/session", json={"agent_id": "agt_nope"}).status_code == 404


def test_session_endpoint_off_without_keys(platform_env):
    with TestClient(platform_env.app) as c:
        assert c.get("/api/modes").json()["livekit"] is False
        assert c.post("/api/livekit/session", json={"mode": "trainer"}).status_code == 400


class Room:
    def __init__(self):
        self.data = []
        lp = self

        class LP:
            async def publish_data(self, payload, reliable=True, topic=""):
                lp.data.append((topic, json.loads(payload)))
        self.local_participant = LP()


class Source:
    def __init__(self):
        self.frames, self.cleared = [], 0

    async def capture_frame(self, f):
        self.frames.append(f)
        await asyncio.sleep(0.02)                          # the SDK paces in real time

    def clear_queue(self):
        self.cleared += 1


def test_bridge_routes_ui_messages_and_handles_barge_in():
    async def run():
        room, src = Room(), Source()
        b = L.LiveKitBridge(room, src, 24000)
        await b.send_json({"type": "agent_text", "text": "नमस्ते"})
        await b.send_json({"type": "seg", "gen": 1, "seg": 1})                  # audio bookkeeping: not sent to the UI
        await b.send_audio(b"\x10\x00" * 24000)                                  # 1 s of voice
        await asyncio.sleep(0.15)
        assert src.frames and all(f.samples_per_channel == 480 for f in src.frames)   # 20 ms frames at 24 kHz
        await b.send_json({"type": "pause"})
        n = len(src.frames)
        await asyncio.sleep(0.1)
        assert len(src.frames) <= n + 1                                           # paused: feeding stopped
        await b.send_json({"type": "clear", "gen": 2})
        assert src.cleared == 1 and not b.buf
        await b.send_json({"type": "agent_hangup"})
        assert [d["type"] for t, d in room.data] == ["agent_text", "agent_hangup"] and all(t == "asha" for t, _ in room.data)
        assert b.hangup
        await b.close()
    asyncio.run(run())


def test_bridge_marks_the_first_audible_frame_of_each_reply_once():
    # WebRTC calls had no "heard at the ear" time: the browser matches this marker to the first sound it plays
    async def run():
        import numpy as np
        room, src = Room(), Source()
        b = L.LiveKitBridge(room, src, 24000)
        voice = (np.full(4800, 4000, np.int16)).tobytes()                    # 200 ms of loud voice
        await b.send_json({"type": "seg", "gen": 1, "seg": 7})
        await b.send_audio(b"\x00\x00" * 2400 + voice + voice)               # 100 ms of lead-in silence first
        await asyncio.sleep(0.35)
        marks = [d for _, d in room.data if d["type"] == "seg_on_air"]
        assert marks == [{"type": "seg_on_air", "seg": 7, "gen": 1}]
        assert len(src.frames) >= 5                                          # sent after the 5 silent frames, not before
        await b.send_json({"type": "seg", "gen": 2, "seg": 8})
        await b.send_json({"type": "clear", "gen": 2})                        # interrupted before any audio: no marker
        await b.send_audio(voice)
        await asyncio.sleep(0.15)
        assert [d["seg"] for _, d in room.data if d["type"] == "seg_on_air"] == [7]
        await b.close()
    asyncio.run(run())
