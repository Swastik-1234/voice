"""Approved claims for the seller pitch (app/agent/claims.py): every claim traces to the plan sheet, the pitch carries one
chosen from the seller's own problem, and an unapproved promise is replaced before it is spoken."""
import asyncio

from app.agent import claims as C
from app.agent import workflow as W
from app.agent.knowledge import BASIC_MONTHLY_PLAN
from app.agent.playbooks import make_playbook
from app.pipeline.session import CallSession
from tests.fakes import FakeLLM, FakeSTT, FakeTTS

# the two promises a real model made in the seller pitch on 2026-12-07
SEEN = ["Basic plan mein aapko direct bulk buyers ke BuyLeads milenge, jahan rate pe kam molbhav hota hai.",
        "Basic plan mein aapko verified bulk buyers milenge jo seedha rate maangte hain, isse baar-baar negotiation se bachenge."]


def test_every_claim_comes_from_the_plan_sheet():
    plan = set(BASIC_MONTHLY_PLAN["benefits"]) | {BASIC_MONTHLY_PLAN["lead_filters"]}
    assert all(c["source"] in plan for c in C.APPROVED_CLAIMS)
    assert all(C.unapproved_promise(c["text"]) is None for c in C.APPROVED_CLAIMS)    # approved text always passes


def test_unapproved_promises_are_caught_and_normal_talk_passes():
    for bad in SEEN + ["Har mahine 50 leads milengi.", "Har mahine leads pakka milengi.", "Isse aapki sales double ho jayegi.",
                       "20 percent zyada orders aayenge.", "Aapka business badh jayega.", "Guaranteed buyers milenge."]:
        assert C.unapproved_promise(bad), bad
    for ok in ["Aap kaunse products bechte hain?", "Mahine mein kitni enquiries aati hain?", "प्लान 2,999 रुपये महीने का है, प्लस 18% GST।",
               "Kya hum Mangalvar 11 baje mil sakte hain?", "Aap 50 products tak catalogue bana sakte hain.",
               "Theek hai, samajh gayi."]:
        assert C.unapproved_promise(ok) is None, ok


def test_the_claim_fits_the_sellers_problem():
    assert C.pick_claim("रेट पर बहुत मोलभाव होता है", ["indiamart"])["id"] == "filters"
    assert C.pick_claim("enquiry late dekhte hain, reply der se hota hai")["id"] == "alerts"
    assert C.pick_claim("buyers ko bharosa nahi hota, naya business hai")["id"] == "verified"
    assert C.pick_claim(None, ["referral"])["id"] == "buyleads" and C.pick_claim(None)["id"] == C.DEFAULT_CLAIM


def test_pitch_step_carries_the_approved_wording():
    st = W.new_state(W.SELLER_WORKFLOW)
    for k, v in {"products": "कॉटन फैब्रिक", "lead_source": ["referral"], "monthly_enquiries": 20.0,
                 "pain_point": "रेट पर बहुत मोलभाव होता है"}.items():
        st["fields"][k].update(value=v, status="confirmed")
    action, say = W.next_step(W.SELLER_WORKFLOW, st)
    assert action == "step_pitch" and C.CLAIMS["filters"]["text"] in say and "add no other promise" in say


def test_live_unapproved_promise_is_replaced_by_the_approved_claim():
    async def run():
        sent = []

        async def send_json(d):
            sent.append(d)

        async def send_audio(b): ...
        pb = make_playbook("seller_pitch", "Ramesh ji")
        pb.flow["fields"]["pain_point"].update(value="रेट पर बहुत मोलभाव होता है", status="confirmed")
        s = CallSession(pb, lambda cb, keyterms=None: FakeSTT(cb), FakeTTS(), FakeLLM(SEEN[0]), send_json, send_audio,
                        state_llm=None)
        s.state = "listening"
        from tests.test_session_flow import say
        await say(s, "रेट पर बहुत मोलभाव होता है")
        spoken = [d["text"] for d in sent if d.get("type") == "agent_text"][-1]
        assert "molbhav" not in spoken.lower() and C.CLAIMS["filters"]["text"] in spoken
        assert any(e["kind"] == "guard_unapproved_claim" for e in s.events)
    asyncio.run(run())
