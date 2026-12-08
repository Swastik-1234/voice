"""The scoreboard (fixed metric table with targets) and the gold set (hand-checked truth for STT and lead fields)."""
import asyncio
import json

from fastapi.testclient import TestClient

from app.analysis import callmetrics, gold


def _rec(call_id="20261204-100000-aaaaaa", source="phone", metrics=None, events=None):
    return {"call_id": call_id, "source": source, "mode": "buyer_qualification", "ai_role": "agent", "duration_s": 60,
            "transcript": [{"role": "assistant", "text": "नमस्ते", "t_start": 0, "t_end": 2},
                           {"role": "user", "text": "पैंतीस पीस चाहिए", "t_start": 3, "t_end": 5},
                           {"role": "assistant", "text": "जी", "t_start": 6, "t_end": 7},
                           {"role": "user", "text": "दिल्ली में", "t_start": 8, "t_end": 9}],
            "metrics": metrics if metrics is not None else [
                {"turn": 1, "overlap": False, "voice_to_voice_ms": 900, "first_audio_ms": 900, "client_v2v_ms": 1000,
                 "commit_ms": 300, "stt_final_ms": 280, "first_token_ms": 550},
                {"turn": 2, "overlap": False, "voice_to_voice_ms": 700, "first_audio_ms": 700, "client_v2v_ms": None,
                 "commit_ms": 250, "stt_final_ms": 240, "first_token_ms": 450},
                {"turn": 3, "overlap": True, "voice_to_voice_ms": 5000}],             # overlapping speech: excluded
            "events": events if events is not None else [{"kind": "barge_in", "stop_ms": 280}, {"kind": "premature_endpoint"},
                                                          {"kind": "llm_fallback"}],
            "agent_segments": [[0, 2], [6, 7]], "user_segments": [[3, 5], [8, 9]]}


CARD = {"ai_role": "agent", "judge": {"overall": 82, "outcome": "qualified"},
        "slots": {"product": "सिलाई मशीन", "quantity": {"value": 35, "unit": "piece"}, "city": "दिल्ली", "timeline": "2-4 days"}}


def test_call_metrics_split_time_by_stage_and_prefer_heard_latency():
    m = callmetrics.call_metrics(_rec(), CARD)
    assert m["channel"] == "phone" and m["reply_turns"] == 2 and m["v2v"] == [1000, 700] and m["v2v_measured"] == 1
    assert m["stages"]["llm"] == [250, 200] and m["stages"]["tts"] == [350, 250] and m["stages"]["net"] == [100]
    assert m["barge_stop_ms"] == [280] and m["cut_ins"] == 1 and m["fallbacks"] == 1 and m["judge"] == 82 and m["qualified"]
    assert m["agent_talk_share"] == 0.5 and not m["silent"]
    trainee = callmetrics.call_metrics({**_rec(), "ai_role": "customer"}, {**CARD, "ai_role": "customer"})
    assert trainee["judge"] is None                         # practice calls score the human, not the agent


def test_summary_has_targets_and_flags_silent_calls():
    silent = {**_rec("20261204-100001-bbbbbb"), "agent_segments": [], "metrics": [], "events": []}
    s = callmetrics.summarize([callmetrics.call_metrics(_rec(), CARD), callmetrics.call_metrics(silent)])
    mt = s["metrics"]
    assert mt["v2v_p50_ms"]["value"] == 850 and mt["v2v_p50_ms"]["status"] == "fail" and mt["v2v_p50_ms"]["measured_share"] == 0.5
    assert mt["silent_call_rate"]["value"] == 0.5 and mt["silent_call_rate"]["status"] == "fail"
    assert mt["barge_stop_p50_ms"]["status"] == "pass" and mt["judge_mean"]["value"] == 82
    assert s["stages"]["llm"]["p50"] == 225 and s["calls"] == 2


def test_gold_scores_wer_and_entities():
    label = gold.template(_rec(), CARD)
    assert [t["asr"] for t in label["turns"]] == ["पैंतीस पीस चाहिए", "दिल्ली में"] and label["slots"]["city"] == "दिल्ली"
    label["turns"][0]["truth"] = "पैंतीस पीस चाहिए"
    label["turns"][1]["truth"] = "दिल्ली में ही"                               # STT dropped a word
    label["slots"] = {"product": "सिलाई मशीन|sewing machine", "quantity": {"value": 35, "unit": "piece"},
                      "city": "Delhi|दिल्ली", "timeline": "next week"}           # agent got timeline wrong
    label["slots_checked"] = True
    sc = gold.score(label, CARD)
    assert sc["word_errors"] == 1 and sc["words"] == 6
    assert sc["fields"] == {"product": True, "quantity": True, "city": True, "timeline": False}
    s = gold.summarize([sc])
    assert s["wer"] == round(1 / 6, 3) and s["entity_accuracy"] == 0.75 and s["per_field"]["timeline"] == {"right": 0, "n": 1}
    wrong_qty = gold.score({**label, "slots": {"quantity": {"value": 100, "unit": "piece"}}}, CARD)
    assert wrong_qty["fields"] == {"quantity": False}
    unchecked = gold.score({**label, "slots_checked": False}, CARD)
    assert unchecked["fields"] == {}                                              # slots not reviewed: no entity claim


def test_scoreboard_and_gold_api(platform_env):
    from app.platform import blobs, db

    rec = _rec()

    async def seed():
        await db.init_db()
        await blobs.blobs().put(f"calls/{rec['call_id']}.json", json.dumps(rec).encode())
        async with db.session() as s:
            s.add(db.Call(id=rec["call_id"], mode="buyer_qualification", status="scored", channel="phone", source="phone",
                          turns=4, started_at=db.now() - 60, record_key=f"calls/{rec['call_id']}.json"))
            s.add(db.Scorecard(call_id=rec["call_id"], card=CARD))
            await s.commit()
    with TestClient(platform_env.app) as c:
        asyncio.run(seed())
        b = c.get("/api/scoreboard?channel=phone").json()
        assert b["calls"] == 1 and b["metrics"]["v2v_p50_ms"]["value"] == 850 and b["per_call"][0]["gold"] is False
        assert c.get("/api/scoreboard?channel=web").json()["calls"] == 0
        g = c.get(f"/api/gold/{rec['call_id']}").json()
        assert g["saved"] is False and len(g["label"]["turns"]) == 2
        label = g["label"]
        label["turns"][1]["truth"] = "दिल्ली में ही"
        label["slots_checked"] = True
        r = c.put(f"/api/gold/{rec['call_id']}", json=label).json()
        assert r["ok"] and r["score"]["word_errors"] == 1 and all(r["score"]["fields"].values())
        assert c.get(f"/api/gold/{rec['call_id']}").json()["saved"] is True
        b = c.get("/api/scoreboard?channel=phone").json()
        assert b["gold"]["calls"] == 1 and b["metrics"]["entity_accuracy"]["value"] == 1.0 and b["per_call"][0]["gold"]
        assert c.put(f"/api/gold/{rec['call_id']}", json={"call_id": "other", "turns": []}).status_code == 400
        assert c.get("/api/gold/..%2Fetc").status_code == 404


def test_health_classifies_alerts_once_and_switches_to_the_backup_voice(monkeypatch):
    from app.platform import consumers, health
    from app.providers.tts_sarvam import SarvamTTS
    sent = []

    async def fake_alert(kind, severity, call_id, detail):
        sent.append((kind, severity, detail))
    monkeypatch.setattr(consumers, "_alert", fake_alert)
    monkeypatch.setattr(SarvamTTS, "out_of_credit", False)
    monkeypatch.setattr(health, "STATE", {})
    monkeypatch.setattr(health, "_last_alert", {})
    assert health.classify("HTTP 402 Payment Required") == "out_of_credit"
    assert health.classify("Insufficient credits in your account") == "out_of_credit"
    assert health.classify("401 Unauthorized") == "auth" and health.classify("429 Too Many Requests") == "rate_limited"
    assert health.classify("connection reset") == "failing"

    async def run():
        health.report("sarvam (tts)", "Insufficient credits")
        health.report("sarvam (tts)", "Insufficient credits")          # same state: no second alert
        await asyncio.sleep(0)
        assert SarvamTTS.out_of_credit and [k for k, *_ in sent] == ["provider_out_of_credit"] and sent[0][1] == "crit"
        from app.console_api import PROVIDER_STATUS
        assert PROVIDER_STATUS["sarvam (tts)"] == "out of credit"
        monkeypatch.setattr(SarvamTTS, "credit_failed_at", 0.0)        # long ago: the monitor retries the cloud voice
        monkeypatch.setattr(health, "backup_voice_up", lambda: asyncio.sleep(0, True))
        SarvamTTS.credit_failed_at = 1.0
        await health.check_once()
        assert not SarvamTTS.out_of_credit
        health.report_ok("sarvam (tts)")
        assert PROVIDER_STATUS["sarvam (tts)"] == "ok"
    asyncio.run(run())


def test_backup_voice_down_is_started_and_alerted(monkeypatch):
    from app.platform import consumers, health
    sent, started = [], []

    async def fake_alert(kind, severity, call_id, detail):
        sent.append(kind)
    monkeypatch.setattr(consumers, "_alert", fake_alert)
    monkeypatch.setattr(health, "STATE", {})
    monkeypatch.setattr(health, "_last_alert", {})
    monkeypatch.setattr(health, "backup_voice_up", lambda: asyncio.sleep(0, False))
    monkeypatch.setattr(health, "start_backup_voice", lambda: started.append(1) or True)

    async def run():
        await health.check_once()
        await asyncio.sleep(0)
    asyncio.run(run())
    assert started and sent == ["provider_down"]


def test_turn_stages_are_disjoint_and_add_up_to_the_reply():
    m = {"endpoint_ms": 210, "commit_ms": 330, "stt_final_ms": 300, "first_token_ms": 560, "first_audio_ms": 900,
         "client_v2v_ms": 960}
    s = callmetrics.turn_stages(m)
    assert s == {"endpoint": 210, "stt": 120, "llm": 230, "tts": 340, "net": 60}
    assert sum(s.values()) == m["client_v2v_ms"]                  # the STT is no longer counted twice
    # the VAD kept firing on noise: the turn ended on stable words, endpoint_ms (1138) > commit_ms (17)
    s = callmetrics.turn_stages({"endpoint_ms": 1138, "commit_ms": 17, "first_token_ms": 300, "first_audio_ms": 700})
    assert s["endpoint"] == 17 and s["stt"] == 0 and s["llm"] == 283 and s["net"] is None
    from app.platform.telemetry import stages
    spans = stages(m)
    assert [n for n, _, _ in spans] == ["endpoint", "stt_final", "llm", "tts", "line"]
    assert all(a == spans[i - 1][2] for i, (_, a, _) in enumerate(spans) if i) and spans[-1][2] == 960
