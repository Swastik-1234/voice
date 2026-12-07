"""Turn-taking regressions from the live call of 2026-12-07 (15:17): short answers held as mid-thought, the agent
resuming over an answer given during its question, and a short reply never finalised."""
import asyncio

from app.pipeline.turn import hold_state, short_answer, silence_budget_ms
from tests.test_session_flow import make
from tests.fakes import FakeLLM

Q_QTY, Q_CITY, Q_TYPE = "आपको कितनी मशीनें चाहिए?", "डिलीवरी किस शहर में चाहिए?", "कौन सी सिलाई मशीन चाहिए?"


def test_short_direct_answers_are_complete():
    for text, ctx in [("2,", Q_QTY), ("पांच सौ,", Q_QTY), ("मुंबई,", Q_CITY), ("lock stitch.", Q_TYPE), ("सही है.", "2 पीस, सही है?")]:
        assert short_answer(text, ctx), text
        assert hold_state(text, ctx) is None and silence_budget_ms(text, ctx) <= 300, text      # was 5 s for "2,"


def test_unfinished_replies_still_wait():
    assert hold_state("मुंबई में, लेकिन", Q_CITY) == "thinking"                    # a real continuation
    assert hold_state("और", Q_QTY) == "thinking"
    assert silence_budget_ms("हमें", Q_CITY) >= 500                                 # "we…": not an answer yet
    assert not short_answer("2,", "ठीक है।")                                        # no question asked: no shortcut


def test_speaking_over_our_question_stops_us_instead_of_resuming():
    async def run():
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM("x"))
        s.state, s.agent_text_now = "speaking", "ठीक है। आपको कौन सी पाइप चाहिए?"
        s.paused_at = s.now() - 2.0                                                 # paused 2 s ago, caller quiet since
        s.last_voice = s.now() - 1.0
        s.user_segments = [[s.now() - 1.5, s.now() - 1.0]]                          # 0.5 s of their voice
        s.in_speech = False
        await s._resume_if_false_alarm()
        kinds = [e["kind"] for e in s.events]
        assert "answered_over_question" in kinds and "resumed" not in kinds
        assert any(d.get("type") == "clear" for d in sent) and s.state == "listening"
        # a cough during a STATEMENT still resumes, exactly as before
        s2, _ = make("buyer_qualification", "PVC Pipe", FakeLLM("x"))
        s2.state, s2.agent_text_now = "speaking", "ठीक है, नोट कर लिया।"
        s2.paused_at, s2.last_voice = s2.now() - 2.0, s2.now() - 1.0
        s2.user_segments, s2.in_speech = [[s2.now() - 1.5, s2.now() - 1.0]], False
        await s2._resume_if_false_alarm()
        assert [e["kind"] for e in s2.events] == ["resumed"]
    asyncio.run(run())
