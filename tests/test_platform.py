"""Platform (phase 1 + 2): agents as versioned data, the event bus, the call worker, the session router, the DB
consumers, the backfill, and a browser call end to end through all of them. No network, no paid APIs."""
import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from app.platform.bus import DEAD, InProcessBus
from app.providers.base import STTStream, TranscriptEvent


# ------------------------------------------------------------------ bus semantics
def test_bus_groups_share_and_fan_out_and_dead_letter(monkeypatch):
    monkeypatch.setattr("app.platform.bus.RETRY_BASE_S", 0)
    async def run():
        b, got, stop = InProcessBus(), {"db": [], "a1": [], "a2": []}, asyncio.Event()

        async def db_h(ev):
            got["db"].append(ev["n"])

        async def a1(ev):
            got["a1"].append(ev["n"])

        async def a2(ev):
            got["a2"].append(ev["n"])

        async def bad(ev):
            raise RuntimeError("boom")
        tasks = [asyncio.create_task(b.consume("s", "db", "c", db_h, stop)),
                 asyncio.create_task(b.consume("s", "an", "c1", a1, stop)),     # two consumers, one group
                 asyncio.create_task(b.consume("s", "an", "c2", a2, stop)),
                 asyncio.create_task(b.consume("s", "bad", "c", bad, stop))]
        for n in range(20):
            await b.publish("s", {"n": n})
        for _ in range(100):
            await asyncio.sleep(0.05)
            if len(got["db"]) == 20 and len(got["a1"]) + len(got["a2"]) == 20 and len(b.events[DEAD]) == 20:
                break
        stop.set()
        await asyncio.gather(*tasks)
        assert got["db"] == list(range(20))                                  # every group sees every event, in order
        assert sorted(got["a1"] + got["a2"]) == list(range(20))              # a group splits its events
        assert len(b.events[DEAD]) == 20                                     # failures are kept, not lost
        assert (await b.lag("s"))["db"] == 0
    asyncio.run(run())


def test_per_call_results_channel_times_out_and_stops_at_done():
    async def run():
        b = InProcessBus()
        await b.publish_result("c1", {"type": "scorecard"})
        await b.publish_result("c1", {"type": "done"})
        assert [m["type"] async for m in b.results_for("c1", 2)] == ["scorecard", "done"]
        t = time.monotonic()
        assert [m async for m in b.results_for("c2", 0.3)] == []            # nobody answers: give up, don't hang
        assert time.monotonic() - t < 1.5
    asyncio.run(run())


# ------------------------------------------------------------------ agents API
def test_agents_seeded_versioned_validated_and_rolled_back(platform_env):
    with TestClient(platform_env.app) as c:
        ags = c.get("/api/agents").json()
        kinds = {a["kind"] for a in ags}
        assert kinds == {"trainer", "buyer_qualification", "seller_pitch"} and len(ags) >= 11
        sunil = next(a for a in ags if a["id"] == "agt_sunil_angry")
        assert sunil["version"] == 1 and sunil["config"]["persona"]["name"] == "Sunil Agarwal"

        cfg = json.loads(json.dumps(sunil["config"]))
        cfg["opening"] = "Haan bolo, kaun?"
        cfg["plan"] = {"silence_timeout_s": 20}
        r = c.put("/api/agents/agt_sunil_angry", json={"config": cfg, "note": "shorter opening"}).json()
        assert r["version"] == 2 and r["config"]["opening"] == "Haan bolo, kaun?"
        vs = c.get("/api/agents/agt_sunil_angry").json()["versions"]
        assert [v["version"] for v in vs] == [2, 1] and vs[0]["note"] == "shorter opening"

        bad = json.loads(json.dumps(cfg))
        del bad["persona"]["name"]
        r = c.put("/api/agents/agt_sunil_angry", json={"config": bad})
        assert r.status_code == 422 and any("persona.name" in e for e in r.json()["errors"])

        assert c.post("/api/agents/agt_sunil_angry/rollback/1").json()["version"] == 1
        assert c.get("/api/agents/agt_sunil_angry").json()["version"] == 1

        new = c.post("/api/agents", json={"kind": "buyer_qualification", "name": "Kavita · tiles",
                                          "config": {"persona": {"buyer_name": "Kavita ji", "city": "Jaipur",
                                                                 "searched": "Ceramic Tiles", "enquiry": "floor tiles"}}}).json()
        assert new["id"].startswith("agt_") and new["version"] == 1
        modes = c.get("/api/modes").json()["modes"]
        assert any(m["id"] == new["id"] for m in modes["buyer_qualification"])
        assert any(m["id"] == "agt_sunil_angry" and m["name"] == "Sunil Agarwal" for m in modes["trainer"])

        assert c.put("/api/numbers/+918047000001", json={"agent_id": new["id"]}).status_code == 200
        assert c.put("/api/numbers/12345", json={"agent_id": new["id"]}).status_code == 422
        assert c.get("/api/numbers").json() == [{"number": "+918047000001", "agent_id": new["id"], "provider": "exotel",
                                                  "business_id": "biz_indiamart"}]
        assert c.delete("/api/numbers/+918047000001").json()["ok"]

        assert c.post(f"/api/agents/{new['id']}/archive", json={"archived": True}).json()["ok"]
        assert all(a["id"] != new["id"] for a in c.get("/api/agents").json())


# ------------------------------------------------------------------ a browser call through gateway -> worker -> bus -> db
class OneLineSTT(STTStream):
    """Hears one caller line after ~0.6 s of audio."""
    def __init__(self, on_event, keyterms=None):
        super().__init__(on_event)
        self.frames = 0

    async def start(self): ...

    async def send_audio(self, pcm16: bytes):
        self.frames += 1
        if self.frames == 20:
            await self.on_event(TranscriptEvent(text="हाँ जी नमस्ते, मैं IndiaMART से बोल रहा हूँ।", is_final=True, confidence=0.93))

    async def finalize(self): ...
    async def close(self): ...


def _drain(w, until: set[str], limit_s: float = 20):
    got, t = [], time.time()
    while time.time() - t < limit_s:
        try:
            m = w.receive()
        except Exception:
            break
        if m.get("type") == "websocket.close":
            break
        if m.get("text"):
            d = json.loads(m["text"])
            got.append(d)
            if d.get("type") in until:
                break
    return got


def test_browser_call_end_to_end_through_the_platform(monkeypatch, platform_env):
    from app.analysis import audit, scorecard
    from app.platform import worker
    monkeypatch.setattr(worker, "make_stt_factory", lambda: OneLineSTT)

    async def fake_build(llm, rec):
        return {"call_id": rec["call_id"], "mode": rec["mode"], "speech": {}, "slots": rec["slots"],
                "judge": {"overall": 77, "outcome": "meeting_booked", "scores": {}}}

    async def fake_audit(rec, path):
        assert str(path).endswith(".wav")
        return {"verdict": "no_quantity_to_verify", "auditor": "fake", "flags": []}
    monkeypatch.setattr(scorecard, "build", fake_build)
    monkeypatch.setattr(audit, "run", fake_audit)
    monkeypatch.setattr("app.providers.make_judge_llm", lambda: None)

    with TestClient(platform_env.app) as c:
        with c.websocket_connect("/ws") as w:
            w.send_text(json.dumps({"type": "start", "mode": "trainer", "scenario": "sunil_angry"}))   # an old-style id
            ready = _drain(w, {"ready"})[-1]
            cid = ready["call_id"]
            frame = b"\x00\x00" * 512
            for _ in range(60):                                   # ~2 s of (silent) microphone
                w.send_bytes(frame)
                time.sleep(0.03)
            time.sleep(2.5)                                       # the turn commits and the supplier answers
            w.send_text(json.dumps({"type": "end"}))
            msgs = _drain(w, {"audit"}, 30)
        types = [m["type"] for m in msgs]
        assert "call_saved" in types and "scorecard" in types and "audit" in types, types
        assert next(m for m in msgs if m["type"] == "scorecard")["judge"]["overall"] == 77

        row = None
        for _ in range(50):                                       # the DB consumer is eventually consistent
            rows = [r for r in c.get("/api/calls").json() if r["call_id"] == cid]
            if rows and rows[0]["status"] == "scored" and rows[0]["audit"]:
                row = rows[0]
                break
            time.sleep(0.1)
        assert row, "call never reached the database"
        assert row["agent_id"] == "agt_sunil_angry" and row["agent_version"] == 1 and row["score"] == 77
        assert row["turns"] >= 2 and row["has_audio"] and row["audit"] == "no_quantity_to_verify"
        d = c.get(f"/api/calls/{cid}").json()
        assert d["call"]["agent_id"] == "agt_sunil_angry" and d["scorecard"]["audit"]["auditor"] == "fake"
        assert c.get(f"/api/calls/{cid}/audio").status_code == 200
        live = c.get("/api/live").json()
        assert live["calls"] == [] and live["workers"][0]["active"] == 0 and live["bus"]["lag"].get("db", 0) == 0


def test_no_free_worker_declines_the_call(monkeypatch, platform_env):
    from app.platform import worker
    monkeypatch.setattr(platform_env, "LOCAL_WORKER", worker.CallWorker(url="local", capacity=0))
    with TestClient(platform_env.app) as c:
        with c.websocket_connect("/ws") as w:
            w.send_text(json.dumps({"type": "start", "agent_id": "agt_neha_curious"}))
            m = json.loads(w.receive_text())
        assert m["type"] == "error" and m["code"] == "busy"


def test_unknown_agent_is_refused(platform_env):
    with TestClient(platform_env.app) as c:
        with c.websocket_connect("/ws") as w:
            w.send_text(json.dumps({"type": "start", "agent_id": "agt_nope"}))
            m = json.loads(w.receive_text())
        assert m["code"] == "unknown_agent"


# ------------------------------------------------------------------ backfill of pre-platform call files
def test_backfill_imports_saved_calls(platform_env):
    from app.config import settings
    settings.calls_dir.mkdir(parents=True, exist_ok=True)
    rec = {"call_id": "20261020-101010-abc123", "mode": "buyer_qualification", "title": "Buyer requirement qualification",
           "context": {"buyer_name": "Suresh ji", "searched": "PVC Pipe"}, "duration_s": 95.0,
           "slots": {"product": "PVC Pipe", "quantity": {"value": 50, "unit": "piece"}, "city": "Indore"},
           "transcript": [{"role": "assistant", "text": "नमस्ते", "t_start": 1.0}, {"role": "user", "text": "हाँ जी", "t_start": 3.0}],
           "metrics": [{"voice_to_voice_ms": 1200}], "events": [{"kind": "whatsapp", "t": 80}], "audio": "x.wav"}
    (settings.calls_dir / "20261020-101010-abc123.json").write_text(json.dumps(rec))
    (settings.calls_dir / "20261020-101010-abc123.score.json").write_text(json.dumps({"judge": {"overall": 64}}))
    with TestClient(platform_env.app) as c:
        rows = c.get("/api/calls").json()
        assert len(rows) == 1
        r = rows[0]
        assert (r["call_id"], r["agent_id"], r["score"], r["qualified"], r["handoff"], r["latency_p50"]) == \
               ("20261020-101010-abc123", "agt_buyer_pvc_pipe", 64, True, True, 1200)
        assert r["lead"] == "PVC Pipe · 50 piece · Indore"
        csv = c.get("/api/leads.csv").text
        assert "20261020-101010-abc123" in csv and "Indore" in csv


@pytest.mark.parametrize("include", [False, True])
def test_simulated_calls_hidden_by_default(platform_env, include):
    from app.config import settings
    settings.calls_dir.mkdir(parents=True, exist_ok=True)
    rec = {"mode": "trainer", "source": "simulator", "context": {"id": "neha_curious", "name": "Neha Sharma"},
           "transcript": [{"role": "assistant", "text": "a"}, {"role": "user", "text": "b"}], "slots": {}}
    (settings.calls_dir / "20261020-111111-sim001.json").write_text(json.dumps(rec))
    with TestClient(platform_env.app) as c:
        rows = c.get(f"/api/calls?include_tests={str(include).lower()}").json()
        assert len(rows) == (1 if include else 0)


def test_calls_of_a_dead_worker_are_closed_by_the_reaper(platform_env):
    from sqlalchemy import select

    from app.platform import consumers, db, live

    async def run():
        await db.init_db()
        async with db.session() as s:
            s.add(db.Call(id="dead-1", mode="trainer", status="live", started_at=db.now() - 300, worker_id="w-gone", turns=6))
            s.add(db.Call(id="alive-1", mode="trainer", status="live", started_at=db.now() - 300, worker_id="w-ok"))
            s.add(db.Call(id="young-1", mode="trainer", status="live", started_at=db.now() - 5, worker_id="w-gone"))
            await s.commit()
        await live.put_call({"call_id": "alive-1", "started_at": 0})
        assert await consumers.reap_lost_calls() == 1
        async with db.session() as s:
            dead, ok, young = await s.get(db.Call, "dead-1"), await s.get(db.Call, "alive-1"), await s.get(db.Call, "young-1")
            alerts = (await s.execute(select(db.Alert))).scalars().all()
        assert (dead.status, dead.end_reason, dead.turns) == ("ended", "worker_lost", 6)
        assert ok.status == "live" and young.status == "live"            # still heartbeating / just started
        assert [a.kind for a in alerts] == ["worker_lost"]
        assert await consumers.reap_lost_calls() == 0                      # idempotent
        await db.reset_engine()
    asyncio.run(run())


def test_pre_publish_check_shows_the_diff_warnings_and_plan_without_saving(platform_env):
    from fastapi.testclient import TestClient
    with TestClient(platform_env.app) as c:
        seller = next(a for a in c.get("/api/agents").json() if a["kind"] == "seller_pitch")
        draft = {**seller["config"], "opening": "Namaste ji, basic plan se aapki sales double ho jayegi!"}
        r = c.post(f"/api/agents/{seller['id']}/check", json={"config": draft}).json()
        assert r["ok"] and {"path": "opening", "change": "added",
                            "new": "Namaste ji, basic plan se aapki sales double ho jayegi!"} in r["diff"]
        assert any("unapproved promise" in w for w in r["warnings"])
        assert r["plan"][0] == "ask products" and r["plan"][-1] == "close with [[MEETING_BOOKED]]"
        assert c.get(f"/api/agents/{seller['id']}").json()["version"] == seller["version"]       # nothing saved
        bad = c.post(f"/api/agents/{seller['id']}/check", json={"config": {"persona": {}}}).json()
        assert bad["ok"] is False and bad["errors"]
