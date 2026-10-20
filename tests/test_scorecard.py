"""Scorecard: the overall is computed in code, and a score from a fallback evaluator is marked provisional."""
import asyncio
from types import SimpleNamespace

from app.agent.playbooks import TRAINER_PERSONAS
from app.analysis import scorecard
from tests.fakes import FakeLLM


class FakeChain(FakeLLM):
    def __init__(self, answered_by):
        super().__init__()
        self.members = [SimpleNamespace(name="sarvam:sarvam-105b"), SimpleNamespace(name="groq:openai/gpt-oss-120b")]
        self.last_used = answered_by

    async def complete_json(self, messages, **kw):
        return {"scores": {k: {"score": 3, "evidence": "absent", "comment": ""} for k in scorecard._criteria("trainer")},
                "outcome": "brushed_off", "summary": "ok"}


def rec():
    return {"call_id": "t", "mode": "trainer", "context": dict(TRAINER_PERSONAS[2]), "slots": {},
            "transcript": [{"role": "assistant", "text": "हाँ बोलो", "t_start": 0.0}, {"role": "user", "text": "नमस्ते सर, आपका बिज़नेस कैसा चल रहा है?", "t_start": 1.0}],
            "user_segments": [], "agent_segments": [], "events": [], "metrics": []}


def test_primary_evaluator_is_not_provisional():
    j = asyncio.run(scorecard.judge(FakeChain("sarvam:sarvam-105b"), rec()))
    assert j["provisional"] is False and j["overall"] == 50          # all 3/5 -> 50, computed in code


def test_fallback_evaluator_is_provisional():
    j = asyncio.run(scorecard.judge(FakeChain("groq:openai/gpt-oss-120b"), rec()))
    assert j["provisional"] is True and j["evaluator"].startswith("groq")
