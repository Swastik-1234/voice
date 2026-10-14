"""LLM-as-judge scorecards with evidence.

Trainer mode  -> grades the HUMAN sales rep (coaching scorecard).
Agent modes   -> grades the AI agent (the same QA a human auditor at IndiaMART would do).

The same judge also labels self-play calls in the gym, so the rubric that coaches people is the
rubric that selects training data for the model: one definition of "good call".
"""
from __future__ import annotations

import json

from app.analysis import followup, speech_metrics
from app.providers.base import LLM

RUBRICS = {
    "trainer": {
        "who": "the HUMAN SALES REP (role 'user'). The customer (role 'assistant') is an AI persona.",
        "criteria": {
            "opening": "Introduced self/company, took permission, stated purpose crisply.",
            "discovery": "Asked open, specific questions about the business, current lead sources, past experience, needs, budget BEFORE pitching.",
            "active_listening": "Referred back to what the customer said; didn't ignore cues; no long monologues.",
            "value_pitch": "Recommended ONE fitting package tied to the customer's stated need; benefits over features.",
            "objection_handling": "Acknowledged, probed the real reason, answered with relevant value; no random discounts or pressure.",
            "closing": "Asked for a concrete next step (payment link, meeting, callback time) and confirmed it.",
        },
    },
    "seller_pitch": {
        "who": "the AI SALES AGENT (role 'assistant') selling IndiaMART packages to a seller (role 'user').",
        "criteria": {
            "discovery_before_pitch": "Asked about the seller's business and pain before recommending.",
            "fit_of_recommendation": "Recommended package matches what the seller said.",
            "objection_handling": "Followed the playbook: acknowledge, probe, reframe; no pressure.",
            "accuracy": "Quoted only provided packages/prices; no invented promises.",
            "next_step": "Secured a concrete next step.",
            "conversational_quality": "Short turns, natural Hinglish, one question at a time.",
        },
    },
    "buyer_qualification": {
        "who": "the AI AGENT (role 'assistant') qualifying a buyer's requirement (role 'user').",
        "criteria": {
            "requirement_capture": "Captured product, key specs, quantity with unit, city, timeline.",
            "entity_confirmation": "Read back quantity+unit and confusable product names; corrected misunderstandings.",
            "adaptivity": "Followed product changes/pivots and vague briefs gracefully.",
            "accuracy": "No invented prices/suppliers/promises; stayed in scope.",
            "escalation_judgement": "Offered WhatsApp/human at the right time (or correctly didn't).",
            "conversational_quality": "Short turns, natural Hinglish, one question at a time, polite close.",
        },
    },
}


def _fmt_transcript(rec: dict) -> str:
    lines = []
    for t in rec["transcript"]:
        mm, ss = divmod(int(t["t_start"]), 60)
        flag = " [interrupted]" if t.get("interrupted") else ""
        lines.append(f"[{mm:02d}:{ss:02d}] {t['role']}: {t['text']}{flag}")
    return "\n".join(lines)


async def judge(llm: LLM, rec: dict) -> dict:
    rubric = RUBRICS[rec["mode"]]
    crit = "\n".join(f"- {k}: {v}" for k, v in rubric["criteria"].items())
    hidden = ""
    if rec["mode"] == "trainer":
        hidden = f"\nCustomer persona's HIDDEN info (the rep had to uncover it): {json.dumps(rec['context']['hidden'], ensure_ascii=False)}"
    msgs = [
        {"role": "system", "content": f"""You are a strict, fair sales-call QA auditor for IndiaMART. Evaluate {rubric['who']}
Score each criterion 1-5 (5 = excellent). Every score needs EVIDENCE: a short exact quote with its [mm:ss] timestamp
from the transcript, or "absent" if the behaviour never happened. Be specific and actionable, in simple English.{hidden}

CRITERIA:
{crit}

Return JSON:
{{"scores": {{"<criterion>": {{"score": 1-5, "evidence": "[mm:ss] quote", "comment": "..."}}}},
  "overall": 0-100, "outcome": "converted|next_step_booked|stalled|lost|qualified|partially_qualified|escalated",
  "strengths": ["..."], "improvements": [{{"at": "mm:ss", "instead_of": "...", "try": "..."}}],
  "missed_opportunities": ["..."], "summary": "2 sentences"}}"""},
        {"role": "user", "content": f"Final structured state: {json.dumps(rec['slots'], ensure_ascii=False)}\n\nTRANSCRIPT:\n{_fmt_transcript(rec)}"},
    ]
    return await llm.complete_json(msgs, max_tokens=6000, reasoning="low")


async def build(llm: LLM, rec: dict) -> dict:
    card = {"call_id": rec["call_id"], "mode": rec["mode"], "ai_role": rec.get("ai_role", "agent"),
            "slots": rec.get("slots"), "speech": speech_metrics.compute(rec)}
    try:
        card["judge"] = await judge(llm, rec)
    except Exception as e:
        card["judge"] = {"error": str(e)[:300]}
    card["followup"] = followup.draft(rec)
    if rec["mode"] == "trainer":
        card["hidden_reveal"] = {
            "persona": rec["context"]["name"], **rec["context"]["hidden"],
            "uncovered": {k: rec["slots"].get(k) for k in ("hidden_objection_uncovered", "budget_uncovered", "real_need_uncovered")},
        }
    return card
