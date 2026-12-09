"""Real-time behaviour of the call engine, measured with REAL recorded speech through the real VAD, turn detector
and barge-in logic, in real time (tests/realtime/bench.py). Each test asserts a measurable promise:

  barge-in      the agent's audio stops within 500 ms of the caller starting to talk over it, from the very first
                line of the call; nothing of the cancelled reply plays after the clear; the LLM stream is released;
                history keeps what the caller actually heard (within 0.25 s of audio)
  backchannel   a short "हाँ" or a cough over the agent never cuts the reply
  turn-taking   a pause between two sentences, or a mid-thought pause after "और", stays ONE caller turn
  latency       voice-to-voice measured at the caller's speaker (playout reports), and its accuracy
Run: .venv/bin/python -m pytest -q tests/test_realtime.py -s   (prints the measured numbers)
"""
import asyncio

import pytest

from tests.realtime.bench import CHARS_PER_S, CLIPS, Bench

# the bench plays a real person's recorded voice (data/asr/real/*.wav), which never goes into git: on a checkout
# without those recordings (CI, a fresh clone) these tests skip instead of failing
pytestmark = pytest.mark.skipif(not any(CLIPS.glob("*.wav")), reason="real-voice clips (data/asr/real/*.wav) are not in this checkout")

OPEN = "नमस्ते सुरेश जी, मैं आशा, इंडियामार्ट से। दो मिनट बात कर सकते हैं?"
LONG = ("जी बिल्कुल, रेट हम आपको अभी बता देते हैं, पर पहले ये बताइए कि आपको किस साइज़ का पाइप चाहिए और डिलीवरी किस शहर "
        "में होगी, ताकि आपको सही सप्लायर मिल सकें।")
SHORT = "जी, ठीक है। डिलीवरी किस शहर में चाहिए?"
# 500 ms: the first-stage pause needs ~320 ms of the caller's voice (so a cough or a "हाँ" never pauses the agent),
# plus VAD onset and the network; LiveKit's default minimum interruption is 0.5 s
STOP_MS, HEARD_TOL_S = 500, 0.25
RESULTS = {}


def run(coro):
    return asyncio.run(coro)


async def _after_opening(b):
    await b.wait_for(lambda: b.sid(OPEN) and b.client.last_audible(b.sid(OPEN)) and b.t() - b.client.last_audible(b.sid(OPEN)) > 0.3, 15)


def _reply_sid(b, text=LONG):
    return b.sid(text)


async def _barge(calibrated: bool):
    """The caller interrupts a long agent line 1.2-1.5 s in. Returns the measured numbers."""
    replies = iter([LONG, SHORT, SHORT, SHORT])
    b = Bench(opening=OPEN if calibrated else OPEN + " " + LONG, reply_fn=lambda m: next(replies))
    mk = {}

    async def script(b):
        if calibrated:
            await _after_opening(b)
            b.say("r05", b.audio_t() + 0.4)                                # "मुझे डेढ़ सौ piece चाहिए।"
            await b.wait_for(lambda: _reply_sid(b) and b.client.first_audible(_reply_sid(b)), 15)
            mk["sid"] = _reply_sid(b)
            await asyncio.sleep(1.5)
        else:
            await b.wait_for(lambda: b.sid(OPEN) and b.client.first_audible(b.sid(OPEN)), 15)
            mk["sid"] = b.sid(OPEN)
            await asyncio.sleep(1.2)
        u = b.say("m01", b.audio_t() + 0.05)                              # "तीन सौ नहीं नहीं चार सौ पीस चाहिए"
        mk["onset"] = b.audio_to_wall(u.start)
        await asyncio.sleep(6)
    await b.run(22 if calibrated else 14, script)
    c, on, sid = b.client, mk["onset"], mk["sid"]
    last = c.last_audible(sid)
    cut = [e for e in b.s.transcript if e.interrupted]
    clear_t = c.first_msg("clear", on)
    out = {"stop_ms": round((last - on) * 1000) if last else None,
           "pause_ms": round((c.first_msg("pause", on) - on) * 1000) if c.first_msg("pause", on) else None,
           "clear_ms": round((clear_t - on) * 1000) if clear_t else None,
           "stale": len(c.stale), "late_dropped": c.dropped_late,
           "heard_s": round(c.audible_s(sid), 2), "recorded_s": round(len(cut[-1].text) / CHARS_PER_S, 2) if cut else None,
           "user_turns": [e.text for e in b.s.transcript if e.role == "user"],
           "events": [e["kind"] for e in b.s.events], "replies_after": len(b.llm.opened_at)}
    if calibrated and clear_t:
        # the LLM streams that were still open when the caller cut in must be released right after the clear
        pairs = list(zip([t - b.t0 for t in b.llm.opened_at], [t - b.t0 for t in b.llm.closed_at]))
        still_open = [c for o, c in pairs if o < on and c > on]
        out["llm_open_at_cut"] = len(still_open)
        out["llm_closed_after_clear_ms"] = round(max((c - clear_t) * 1000 for c in still_open)) if still_open else 0
    return out


def test_barge_in_mid_reply():
    m = RESULTS["barge_in"] = run(_barge(True))
    print("\nbarge-in mid reply:", m)
    assert m["stop_ms"] is not None and m["stop_ms"] <= STOP_MS, m
    assert m["stale"] == 0, m
    assert m["recorded_s"] is not None and abs(m["recorded_s"] - m["heard_s"]) <= HEARD_TOL_S, m
    assert m["user_turns"][-1].startswith("तीन सौ नहीं"), m
    assert "barge_in" in m["events"] and m["replies_after"] >= 2, m      # interrupted, then answered the new words
    assert m.get("llm_closed_after_clear_ms") is not None and m["llm_closed_after_clear_ms"] <= 300, m


def test_barge_in_on_the_opening_line_before_any_calibration():
    m = RESULTS["barge_in_opening"] = run(_barge(False))
    print("\nbarge-in on the opening (caller never spoke before):", m)
    assert m["stop_ms"] is not None and m["stop_ms"] <= STOP_MS, m
    assert m["stale"] == 0
    assert m["recorded_s"] is not None and abs(m["recorded_s"] - m["heard_s"]) <= HEARD_TOL_S, m


async def _overlay(kind: str):
    """A backchannel or a cough while the agent speaks a long line: the line must play to the end."""
    replies = iter([LONG, SHORT, SHORT])
    b = Bench(opening=OPEN, reply_fn=lambda m: next(replies))

    async def script(b):
        await _after_opening(b)
        b.say("r05", b.audio_t() + 0.4)
        await b.wait_for(lambda: _reply_sid(b) and b.client.first_audible(_reply_sid(b)), 15)
        await asyncio.sleep(2.0)
        if kind == "haan":
            b.say("r00", b.audio_t() + 0.05, text="हाँ", cut=(0.95, 1.40))    # the first word of a real "हाँ, ..."
        else:
            b.burst(b.audio_t() + 0.05, 0.25)
        await asyncio.sleep(12)
    await b.run(26, script)
    sid = _reply_sid(b)
    st = next(x for x in b.tts.streams if x.sid == sid)
    return {"played_s": round(b.client.audible_s(sid), 2), "reply_s": round(st.total_s(), 2),
            "events": [e["kind"] for e in b.s.events], "stale": len(b.client.stale),
            "user_turns": [e.text for e in b.s.transcript if e.role == "user"]}


def test_backchannel_haan_does_not_cut_the_agent():
    m = RESULTS["backchannel"] = run(_overlay("haan"))
    print("\nbackchannel 'हाँ' over the agent:", m)
    assert "barge_in" not in m["events"], m
    assert m["played_s"] >= m["reply_s"] - 0.15, m                     # the whole line was heard


def test_cough_does_not_cut_the_agent():
    m = RESULTS["cough"] = run(_overlay("cough"))
    print("\ncough over the agent:", m)
    assert "barge_in" not in m["events"], m
    assert m["played_s"] >= m["reply_s"] - 0.15, m
    assert m["events"].count("soft_pause") == m["events"].count("resumed"), m    # any pause was resumed


async def _echo(db: float, barge: bool):
    """The agent's own voice leaking back from the caller's speakers into their mic (laptop speakers, weak AEC)."""
    replies = iter([LONG, SHORT, SHORT, SHORT])
    b = Bench(opening=OPEN, reply_fn=lambda m: next(replies), echo_db=db)
    mk = {}

    async def script(b):
        await _after_opening(b)
        b.say("r05", b.audio_t() + 0.4)
        await b.wait_for(lambda: _reply_sid(b) and b.client.first_audible(_reply_sid(b)), 15)
        if barge:
            await asyncio.sleep(1.5)
            mk["on"] = b.audio_to_wall(b.say("m01", b.audio_t() + 0.05).start)
        await asyncio.sleep(12)
    await b.run(26, script)
    sid, ev = _reply_sid(b), [e["kind"] for e in b.s.events]
    out = {"echo_db": db, "soft_pauses": ev.count("soft_pause"), "barge_ins": ev.count("barge_in")}
    if barge:
        out["stop_ms"] = round((b.client.last_audible(sid) - mk["on"]) * 1000)
    else:
        st = next(x for x in b.tts.streams if x.sid == sid)
        out["played_s"], out["reply_s"] = round(b.client.audible_s(sid), 2), round(st.total_s(), 2)
    return out


def test_own_echo_never_pauses_the_agent():
    """A live call (2026-12-02) froze the agent 5x for 1.3 s on its own echo. At -12 dB echo: no pause at all."""
    m = RESULTS["echo"] = run(_echo(-12, False))
    print("\nown echo at -12 dB:", m)
    assert m["soft_pauses"] == 0 and m["barge_ins"] == 0, m
    assert m["played_s"] >= m["reply_s"] - 0.15, m


def test_barge_in_still_works_with_echo():
    m = RESULTS["echo_barge"] = run(_echo(-12, True))
    print("\nbarge-in with -12 dB echo:", m)
    assert m["barge_ins"] >= 1 and m["stop_ms"] <= STOP_MS, m


async def _two_parts(first: tuple, second: tuple, gap_s: float):
    b = Bench(opening=OPEN, reply_fn=lambda m: SHORT)

    async def script(b):
        await _after_opening(b)
        u = b.say(first[0], b.audio_t() + 0.4, text=first[1])
        await b.wait_for(lambda: b.audio_t() > u.end + gap_s, 15)
        b.say(second[0], b.audio_t(), text=second[1])
        await asyncio.sleep(6)
    await b.run(22, script)
    return {"user_turns": [e.text for e in b.s.transcript if e.role == "user"],
            "events": [e["kind"] for e in b.s.events],
            "agent_cut": [e.text for e in b.s.transcript if e.interrupted]}


def test_two_sentence_answer_with_a_natural_pause_is_one_turn():
    b = Bench(opening=OPEN, reply_fn=lambda m: SHORT)

    async def script(b):
        await _after_opening(b)
        b.say("r02", b.audio_t() + 0.4)             # "जी, पाँच सौ piece ही हैं। अब ये बताइए..." (0.45 s pause inside)
        await asyncio.sleep(9)
    run(b.run(20, script))
    turns = [e.text for e in b.s.transcript if e.role == "user"]
    RESULTS["two_sentences"] = {"user_turns": turns, "events": [e["kind"] for e in b.s.events]}
    print("\ntwo sentences, natural pause:", RESULTS["two_sentences"])
    assert len(turns) == 1 and turns[0].startswith("जी, पाँच सौ") and turns[0].endswith("रहेगा?"), turns
    assert turns[0].count("पाँच सौ") == 1, turns                       # never duplicated by the undo
    assert not [e for e in b.s.transcript if e.interrupted]


def test_mid_thought_pause_after_aur_is_not_cut():
    m = RESULTS["mid_thought"] = run(_two_parts(("r05", "मुझे डेढ़ सौ piece चाहिए और"), ("r00", "दिल्ली में डिलीवरी चाहिए।"), 1.1))
    print("\nmid-thought pause after 'और' (1.1 s):", m)
    assert len(m["user_turns"]) == 1 and "दिल्ली" in m["user_turns"][0], m


async def _latency(llm_s: float, tts_s: float, net_s: float = 0.04):
    """Four caller answers in one call; per turn: when the final transcript arrived, the commit, the first token,
    the first audio sent, and the moment it became audible at the caller (client playout report)."""
    answers = [SHORT, "अच्छा, कितने दिन में चाहिए?", "समझ गई। और कुछ?", "ठीक है, नोट कर लिया।"]

    def reply(msgs):                              # the same caller words always get the same reply (drafts too)
        return answers[sum(1 for m in msgs if m["role"] == "user") % len(answers)]
    b = Bench(opening=OPEN, reply_fn=reply, llm_ttft_s=llm_s, tts_ttfb_s=tts_s, net_delay_s=net_s)
    ends = []

    async def script(b):
        await _after_opening(b)
        for c in ("r05", "r00", "m10", "r01"):
            u = b.say(c, b.audio_t() + 0.3)
            ends.append(b.audio_to_wall(u.end))
            n = len(b.s.metrics)
            await b.wait_for(lambda: len(b.s.metrics) > n and b.s.state == "listening" and b.client.playing_sid is None, 20)
            await asyncio.sleep(0.5)
    await b.run(60, script)
    ms = b.s.metrics
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    return {"turns": len(ms), "stt_final": med([m.stt_final_ms for m in ms if m.stt_final_ms]),
            "commit": med([m.commit_ms for m in ms]), "first_token": med([m.first_token_ms for m in ms if m.first_token_ms]),
            "first_audio_sent": med([m.first_audio_ms for m in ms if m.first_audio_ms]),
            "at_ear": med([m.client_v2v_ms for m in ms if m.client_v2v_ms is not None]),
            "overhead": med([m.client_v2v_ms - m.stt_final_ms - m.llm_ttft_ms - m.tts_ttfb_ms for m in ms
                             if m.client_v2v_ms is not None and m.stt_final_ms]),
            "ack_at": med([m.ack_ms for m in ms if m.ack_ms]), "drafts_reused": sum(m.speculative for m in ms),
            "llm_calls": len(b.llm.opened_at)}


def test_voice_to_voice_with_sarvam_timings():
    """Sarvam LLM first token ~250 ms and Bulbul first audio ~340 ms (measured, RESULTS §17), 40 ms network."""
    m = RESULTS["v2v_sarvam"] = run(_latency(0.25, 0.34))
    print("\nvoice-to-voice, Sarvam timings:", m)
    assert m["turns"] == 4 and m["at_ear"] <= 1100, m
    # what WE add on top of the vendors (STT final, LLM, TTS): commit decision, first phrase, network, jitter buffer
    assert m["overhead"] <= 200, m


def test_voice_to_voice_reaches_800_ms_with_a_fast_voice():
    """The video's target, ~800 ms caller-stops -> agent-audible, is met once the voice's first audio is ~120 ms."""
    m = RESULTS["v2v_fast_tts"] = run(_latency(0.25, 0.12))
    print("\nvoice-to-voice, 120 ms TTS:", m)
    assert m["at_ear"] <= 860, m


def test_reported_latency_matches_what_the_caller_hears():
    b = Bench(opening=OPEN, reply_fn=lambda m: SHORT, net_delay_s=0.04)
    mk = {}

    async def script(b):
        await _after_opening(b)
        u = b.say("r05", b.audio_t() + 0.4)
        mk["end"] = b.audio_to_wall(u.end)
        await asyncio.sleep(6)
    run(b.run(16, script))
    first = b.client.first_audible(b.sid(SHORT))
    m = b.s.metrics[-1]
    truth = (first - mk["end"]) * 1000
    RESULTS["v2v_accuracy"] = {"true_ms": round(truth), "reported_ms": m.client_v2v_ms, "old_server_estimate_ms": m.voice_to_voice_ms}
    print("\nlatency accuracy:", RESULTS["v2v_accuracy"])
    assert m.client_v2v_ms is not None and abs(m.client_v2v_ms - truth) <= 60, RESULTS["v2v_accuracy"]


@pytest.fixture(scope="module", autouse=True)
def summary():
    yield
    if RESULTS:
        print("\n\n=== real-time bench ===")
        for k, v in RESULTS.items():
            print(f"{k:18s} {v}")
