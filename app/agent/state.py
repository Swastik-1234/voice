"""Structured call state.

hints_for_turn()  - runs in the LATENCY PATH, so it is local and ~1 ms: catalogue fuzzy-match, quantity
                    parsing, confusable-product warnings, low-ASR-confidence warning.
update()          - runs in the BACKGROUND after each user turn: a small LLM fills the slot JSON
                    (lead fields / objections / persona meters) + a confidence score that drives handoff.
"""
from __future__ import annotations

import json
import re
import logging

from app.agent import tracker, workflow
from app.agent.entities import extract_quantities, same_quantity
from app.agent.knowledge import CITY_HI, confusable_with, match_city, search_catalog
from app.agent.playbooks import Playbook
from app.providers.base import LLM

log = logging.getLogger("state")

LOW_ASR_CONF = 0.70
AFFIRM = {"हां", "हाँ", "हा", "जी", "सही", "है", "ठीक", "बिल्कुल", "yes", "haan", "han", "ji", "sahi", "hai", "theek",
          "ok", "okay", "ओके", "correct", "right", "हम्म"}


NEGATIONS = {"नहीं", "नही", "ना", "nahi", "nahin", "nai", "na", "no", "galat", "गलत", "wrong", "नो"}


def is_readback(agent_text: str) -> bool:
    """The agent's last line asked the caller to confirm a quantity ("2,500 मीटर, सही है?")."""
    return "?" in agent_text and any(q["unit"] for q in extract_quantities(agent_text))


def hints_for_turn(pb: Playbook, user_text: str, asr_conf: float, low_conf_streak: int, last_agent: str = "") -> str:
    lines = [f"CALL STATE (live, private): {json.dumps(pb.slots, ensure_ascii=False)}"]
    consistent = False      # the caller's words fit what we asked/know: low ASR confidence alone is no reason to re-ask
    lead_after = None
    if pb.id == "buyer_qualification":
        hits = [h for h in search_catalog(user_text) if h["score"] >= 80]
        if hits:
            other = confusable_with(hits[0]["name"])
            if other:
                lines.append(f"WARNING: '{hits[0]['name']}' is easily confused with '{other}'. Confirm which one.")
        if pb.lead is None:
            _legacy_buyer_hints(pb, user_text, lines)
            consistent = consistent or _legacy_consistent(pb, user_text)
        if pb.lead is not None:
            # the lead form decides what is settled and what to ask next (pure: the draft and the commit agree)
            lead_after = tracker.observe(pb.lead, user_text, last_agent, pb.context)
            changed = any(lead_after[k]["value"] != pb.lead[k]["value"] or lead_after[k]["status"] != pb.lead[k]["status"]
                          for k in tracker.FIELDS)
            consistent = consistent or changed          # the words fit the form: low ASR confidence alone is no reason to re-ask
    words = re.sub(r"[^\w\u0900-\u097F ]", " ", user_text.lower()).split()
    readback = pb.ai_role == "agent" and is_readback(last_agent)
    if readback and words and any(w in NEGATIONS for w in words[:3]):
        # an explicit "no" to a read-back: the value we read back is wrong, whatever the tracker thinks
        consistent = True
        lines.append("The caller said NO to your read-back. Do NOT keep the value you read back; ask for the correct "
                     "quantity (and unit) in one short question.")
    elif readback and len(words) == 1 and words[0] in AFFIRM and asr_conf < 0.65:
        # a lone, unclear "हां" is the classic flipped negation ("नहीं" heard as "हां", Arth V2's error taxonomy):
        # confirming a wrong quantity on it is the most expensive mistake a qualifier can make
        lines.append(f"The caller's 'yes' to your read-back was unclear (confidence {asr_conf:.2f}); it may have been "
                     f"'नहीं'. Ask once more, plainly: confirm the quantity with 'हाँ या नहीं?'.")
    elif words and len(words) <= 4 and all(w in AFFIRM for w in words):
        consistent = True                       # "हां सही है" at 0.6 confidence is still a yes
    if asr_conf < LOW_ASR_CONF and not consistent:
        lines.append(f"Speech recognition confidence was low ({asr_conf:.2f}). Briefly confirm what you heard (one short question).")
    if low_conf_streak >= 2 and pb.ai_role == "agent":
        lines.append("You have failed to understand twice. Offer a WhatsApp follow-up or a human colleague ([[WHATSAPP]] / [[HANDOFF]]).")
    if lead_after is not None:
        lines.append(tracker.directive(lead_after))
    if pb.flow is not None and pb.flow_spec:
        lines.append(workflow.directive(pb.flow_spec, workflow.observe(pb.flow_spec, pb.flow, user_text, last_agent)))
    return "\n".join(lines)


def _legacy_consistent(pb: Playbook, user_text: str) -> bool:
    prev = pb.slots.get("quantity") if isinstance(pb.slots.get("quantity"), dict) else None
    qs = extract_quantities(user_text)
    city = match_city(user_text, [pb.context.get("city")] if pb.context.get("city") else None)
    return bool(city) or bool(qs and prev and (same_quantity(qs[0], prev) or (not qs[0]["unit"] and abs(
        qs[0]["value"] - (prev.get("value") or -1)) < 1e-6)))


def _legacy_buyer_hints(pb: Playbook, user_text: str, lines: list[str]) -> None:
    """The hints before the lead tracker (LEAD_TRACKER=off): kept as the A/B baseline."""
    hits = [h for h in search_catalog(user_text) if h["score"] >= 80]
    if hits:
        lines.append(f"Catalogue match for what caller just said: {hits[0]['name']} -> ask about {', '.join(hits[0]['specs'][:2])}.")
    qs = extract_quantities(user_text)
    prev = pb.slots.get("quantity") if isinstance(pb.slots.get("quantity"), dict) else None
    expected_city = pb.context.get("city")
    city = match_city(user_text, [expected_city] if expected_city else None)
    if city:
        if city[1].lower() == city[0].lower() or city[1] in CITY_HI:
            lines.append(f"Caller's city: {city[0]}. Accept it; do NOT ask the city again.")
        else:
            lines.append(f"Caller probably said the city {city[0]} (heard '{city[1]}'). If you asked for the city, "
                         f"accept it and move on; do not ask again.")
    if qs and prev and not qs[0]["unit"] and prev.get("unit") and abs(qs[0]["value"] - (prev.get("value") or -1)) < 1e-6:
        lines.append(f"Caller repeated {qs[0]['value']:g}: matches {prev.get('value')} {prev.get('unit')} we have. "
                     f"Treat as confirmed and move to the next question.")
    elif qs and prev and qs[0]["unit"] and same_quantity(qs[0], prev):
        lines.append(f"Caller confirmed {prev.get('value')} {prev.get('unit')} again. Treat as confirmed; do NOT read it "
                     f"back again, move to the next question.")
    elif qs:
        q = qs[0]
        if prev and pb.slots.get("confirmed_quantity") and q["unit"] and not same_quantity(q, prev):
            lines.append(f"CONFLICT: caller earlier CONFIRMED {prev.get('value')} {prev.get('unit')}, but now we heard "
                         f"{q['value']:g} {q['unit']}. Do not assume either; ask which one is correct.")
        elif q["unit"]:
            lines.append(f"Parsed quantity: {q['value']:g} {q['unit']}. Read it back to confirm.")
        else:
            lines.append(f"Heard number {q['value']:g} but NO UNIT. Ask the unit (kg / piece / meter...).")


def commit_turn(pb: Playbook, user_text: str, last_agent: str = "") -> None:
    """The caller's turn is final: apply it to the lead form / workflow and mirror it into pb.slots."""
    if pb.lead is not None:
        pb.lead = tracker.observe(pb.lead, user_text, last_agent, pb.context)
        pb.slots = tracker.to_slots(pb.lead, pb.slots)
    if pb.flow is not None and pb.flow_spec:
        pb.flow = workflow.observe(pb.flow_spec, pb.flow, user_text, last_agent)
        if pb.id == "seller_pitch":
            pb.slots = workflow.to_seller_slots(pb.flow, pb.slots)


_UPDATE_INSTRUCTIONS = {
    "buyer_qualification": """Update the buyer lead JSON from the conversation. Fields: product (catalogue name), specs (object),
quantity {"value": number, "unit": str} or null, city, timeline, purpose, confirmed_quantity (true only if the buyer
explicitly agreed to a read-back), confirmed_product.""",
    "seller_pitch": """Update the seller sales JSON. Fields: products, current_lead_sources, monthly_enquiries, pain_points (list),
recommended_package, objections_raised (list of: price_too_high, bad_lead_quality_before, no_time_busy,
already_on_other_platform, need_to_think_discuss_partner, send_details_on_whatsapp), next_step.""",
    "trainer": """You track how the SUPPLIER persona (assistant role) feels about the sales trainee (user role) on a practice
call. Fields: interest (0-100), patience (0-100), hidden_objection_uncovered (bool: the trainee got the supplier to say
their hidden objection), real_need_uncovered (bool), plan_pitched (bool: the trainee explained the basic monthly plan),
meeting_asked (bool: the trainee clearly asked for a meeting/visit), outcome ("ongoing"|"meeting_booked"|"follow_up"|"hung_up").
Raise interest for questions about the supplier's business, listening, and value tied to their need. Drop patience for
long monologues (>30 s), jargon, pushing after a no, arguing, or ignoring what the supplier said. Change by 5-20 per turn.""",
}


HINT_PREFIX = "[CALL STATE - private, never read aloud]"


# Long calls: the full history made every turn slower (first-token time grows with the prompt) and, past a point,
# drowned the persona's instructions. Keep the last WINDOW_KEEP messages verbatim and fold everything older into a
# short digest. The cut moves in steps of WINDOW_STEP messages, so the prompt prefix stays byte-identical between
# steps and a provider/local prefix cache keeps hitting.
WINDOW_START, WINDOW_KEEP, WINDOW_STEP = 36, 24, 12
DIGEST_HEAD = "EARLIER IN THIS CALL (summary of the older turns, oldest first; the caller already said these):"


def window_history(history: list[dict]) -> list[dict]:
    if not history or history[0]["role"] != "system":
        return history
    convo = history[1:]
    if len(convo) <= WINDOW_START:
        return history
    cut = ((len(convo) - WINDOW_KEEP) // WINDOW_STEP) * WINDOW_STEP
    old, recent = convo[:cut], convo[cut:]
    lines = []
    for m in old:
        if m["role"] == "system":
            continue
        who = "Caller" if m["role"] == "user" else "You"
        t = " ".join(str(m["content"]).split())
        lines.append(f"- {who}: {t[:140] + ('…' if len(t) > 140 else '')}")
    if len(lines) > 40:                     # bounded: how the call began + the most recent older turns
        lines = lines[:6] + ["- …"] + lines[-34:]
    digest = DIGEST_HEAD + "\n" + "\n".join(lines)
    return [{"role": "system", "content": history[0]["content"] + "\n\n" + digest}] + recent


def build_messages(history: list[dict], hints: str, student: bool = False) -> list[dict]:
    """Exactly what the talker LLM sees on every turn: live calls, the gym and the fine-tuning data all
    use this one function, so the small model is trained on the same input format it will serve."""
    history = window_history(history)
    msgs = history[:-1] + [{"role": "system", "content": hints}] + history[-1:]
    return to_student_messages(msgs) if student else msgs


def to_student_messages(msgs: list[dict]) -> list[dict]:
    """Student chat format: one system prompt at the top; the per-turn private hint is folded into the
    caller's message. Many small-model chat templates reject system messages mid-conversation, and a
    fixed system prefix keeps the KV/prefix cache warm across turns when serving locally."""
    out = [msgs[0]]
    pending_hint = None
    for m in msgs[1:]:
        if m["role"] == "system":
            pending_hint = m["content"]
            continue
        if m["role"] == "user" and pending_hint:
            out.append({"role": "user", "content": f"{HINT_PREFIX}\n{pending_hint}\n\n[CALLER]: {m['content']}"})
            pending_hint = None
        else:
            out.append(dict(m))
    return out


async def update(llm: LLM, pb: Playbook, history: list[dict]) -> dict:
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-8:] if m["role"] != "system")
    extra = ""
    if pb.id == "trainer":
        extra = f"\nPersona hidden info for scoring: {json.dumps(pb.context['hidden'], ensure_ascii=False)}"
    msgs = [
        {"role": "system", "content": _UPDATE_INSTRUCTIONS[pb.id] + extra +
         '\nReturn JSON: {"slots": {...all fields...}, "understanding_confidence": 0-1, '
         '"needs_human": bool, "sentiment": "positive|neutral|negative|angry"}'},
        {"role": "user", "content": f"Current JSON: {json.dumps(pb.slots, ensure_ascii=False)}\n\nConversation:\n{convo}"},
    ]
    try:
        out = await llm.complete_json(msgs, reasoning=None, max_tokens=500)   # extraction needs no thinking
    except Exception as e:
        log.warning("state update failed: %s", e)
        return {}
    slots = out.get("slots") or {}
    q = slots.get("quantity")
    if isinstance(q, dict) and q.get("value") is not None and not grounded_quantity(q, history):
        # The extractor "repairs" garbled speech: "दिहाई हेज़ा" (ढाई हज़ार = 2500) became 1500, and the agent then read
        # back a number the caller never said. A quantity is only accepted if the caller's own words contain it.
        log.info("dropped ungrounded quantity %s", q)
        slots.pop("quantity")
        slots.pop("confirmed_quantity", None)
    for k in pb.slots:
        if k == "outcome" and pb.slots.get("outcome") not in (None, "ongoing"):
            continue                    # set by the persona's own [[MEETING_BOOKED]]/[[END_CALL]]: that is ground truth
        if k in slots and slots[k] not in (None, "", [], {}):
            pb.slots[k] = slots[k]
    if pb.lead is not None:
        # the extractor fills gaps only: what the caller's own words settled (kept by the tracker) wins
        pb.lead = tracker.merge_extractor(pb.lead, slots)
        pb.slots = tracker.to_slots(pb.lead, pb.slots)
    if pb.flow is not None and pb.id == "seller_pitch":
        pb.slots = workflow.to_seller_slots(pb.flow, pb.slots)          # the workflow's values win over the extractor
    return out


def _affirmative(text: str) -> bool:
    words = re.sub(r"[^\w\u0900-\u097F ]", " ", text.lower()).split()
    return bool(words) and len(words) <= 6 and sum(w in AFFIRM for w in words) >= max(1, len(words) - 1)


def grounded_quantity(q: dict, history: list[dict]) -> bool:
    """Grounded = the caller said this number, OR the agent read it back as a question and the caller's next turn
    was a clear yes (read-back + explicit confirmation, the standard call-centre protocol)."""
    try:
        v = float(q["value"])
    except (TypeError, ValueError):
        return False
    same = lambda text: any(abs(x["value"] - v) < 1e-6 for x in extract_quantities(text))
    for i, m in enumerate(history):
        if m["role"] == "user" and same(m["content"]):
            return True
        if (m["role"] == "assistant" and "?" in m["content"] and same(m["content"]) and i + 1 < len(history)
                and history[i + 1]["role"] == "user" and _affirmative(history[i + 1]["content"])):
            return True
    return False
