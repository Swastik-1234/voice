"""The workflow engine (app/agent/workflow.py) on the seller agent: discovery -> pitch -> meeting -> one read-back ->
close; asked fields are not asked again; validation of custom workflows; the session sees the plan in its hints."""
from app.agent import workflow as W
from app.agent.playbooks import make_playbook
from app.agent.state import commit_turn, hints_for_turn
from app.platform import agents

S = W.SELLER_WORKFLOW


def pb():
    return make_playbook("seller_pitch", "Ramesh ji")


def step(p):
    return W.next_step(p.flow_spec, p.flow)[0]


def say(p, caller, agent):
    commit_turn(p, caller, agent)
    return p.flow


def test_seller_flow_end_to_end():
    p = pb()
    assert step(p) == "ask_products"
    say(p, "हाँ जी बोलिए", p.opening)
    say(p, "हम कॉटन ग्रे फैब्रिक बनाते हैं", "आप कौन से प्रोडक्ट्स बेचते हैं?")
    assert p.flow["fields"]["products"]["status"] == "confirmed" and step(p) == "ask_lead_source"
    say(p, "ज़्यादातर पुराने ग्राहक और कुछ इंडियामार्ट से", "अभी आपके buyers कहाँ से आते हैं?")
    assert sorted(p.flow["fields"]["lead_source"]["value"]) == ["indiamart", "referral"]
    assert p.slots["current_lead_sources"] in ("indiamart, referral", "referral, indiamart")
    assert step(p) == "ask_monthly_enquiries"                   # discovery first, the pitch after it
    say(p, "महीने में बीस पच्चीस", "महीने में कितनी इन्क्वायरी आती हैं?")
    say(p, "रेट पर बहुत मोलभाव होता है", "सबसे बड़ी दिक्कत क्या है?")
    assert step(p) == "step_pitch"
    pitch = W.next_step(S, p.flow)[1]
    assert "कॉटन ग्रे फैब्रिक" in pitch and "मोलभाव" in pitch                  # tied to what they said
    assert "Do NOT ask any question" in W.directive(S, p.flow)
    say(p, "हाँ", "प्लान में आपको हर हफ्ते verified BuyLeads मिलेंगी, जो आपके फैब्रिक के buyers हैं।")
    assert p.flow["steps"]["pitch"] and step(p) == "ask_meeting_time"
    say(p, "मंगलवार 11 बजे", "क्या हम मंगलवार या बुधवार को दस मिनट मिल सकते हैं? कब मिलें?")
    assert p.flow["fields"]["meeting_time"]["status"] == "heard" and step(p) == "confirm_meeting_time"
    say(p, "हाँ ठीक है", "तो मंगलवार 11 बजे, ठीक है?")
    assert p.flow["fields"]["meeting_time"]["status"] == "confirmed" and step(p) == "close"
    assert "[[MEETING_BOOKED]]" in W.next_step(S, p.flow)[1] and p.slots["next_step"].startswith("meeting:")


def test_no_to_the_meeting_readback_asks_again_and_a_correction_is_read_back():
    p = pb()
    for k in ("products", "lead_source"):
        p.flow["fields"][k].update(value="x", status="confirmed")
    p.flow["steps"]["pitch"] = True
    for k in ("monthly_enquiries", "pain_point"):
        p.flow["fields"][k]["asked"] = 1
    p.flow["fields"]["meeting_time"].update(value="सोमवार 11 बजे", status="heard")
    assert step(p) == "confirm_meeting_time"
    say(p, "नहीं, बुधवार शाम 4 बजे", "तो सोमवार 11 बजे, ठीक है?")
    f = p.flow["fields"]["meeting_time"]
    assert "बुधवार" in f["value"] and f["status"] == "heard" and step(p) == "confirm_meeting_time"


def test_a_field_is_asked_at_most_twice_then_the_flow_moves_on():
    p = pb()
    say(p, "हम्म", "आप कौन से प्रोडक्ट्स बेचते हैं?")
    say(p, "हाँ", "आप क्या बनाते हैं, कौन से प्रोडक्ट्स?")
    assert p.flow["fields"]["products"]["asked"] == 2 and step(p) == "ask_lead_source"


def test_hints_carry_the_plan_and_are_pure():
    p = pb()
    before = repr(p.flow)
    h = hints_for_turn(p, "हम फैब्रिक बनाते हैं", 0.9, 0, "आप कौन से प्रोडक्ट्स बेचते हैं?")
    assert "CALL PLAN" in h and "NEXT STEP (ask_lead_source)" in h and repr(p.flow) == before


def test_custom_workflow_is_validated_and_used():
    bad = {"fields": [{"name": "x", "type": "colour"}], "steps": [{"name": "s", "after_fields": ["nope"]}]}
    errs = W.validate(bad)
    assert any("type" in e for e in errs) and any("unknown fields" in e for e in errs)
    cfg = agents.builtin_agents()
    seller = next(a for a in cfg if a["kind"] == "seller_pitch")["config"]
    assert any(e.startswith("workflow:") for e in agents.validate("seller_pitch", {**seller, "workflow": bad}))
    mine = {"fields": [{"name": "city", "type": "text", "ask": "their city", "cues": ["शहर"], "required": True}],
            "close": {"say": "Thank them."}}
    assert agents.validate("seller_pitch", {**seller, "workflow": mine}) == []
    p = agents.playbook("seller_pitch", {**seller, "workflow": mine})
    assert W.next_step(p.flow_spec, p.flow)[0] == "ask_city"
