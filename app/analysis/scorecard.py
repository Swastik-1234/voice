"""LLM-as-judge scorecards with evidence.

Trainer mode  -> grades the HUMAN sales rep (coaching scorecard).
Agent modes   -> grades the AI agent (the same QA a human auditor at IndiaMART would do).

The same judge also labels self-play calls in the gym, so the rubric that coaches people is the
rubric that selects training data for the model: one definition of "good call".
"""
from __future__ import annotations

import json
import re

from app.analysis import followup, speech_metrics
from app.providers.base import LLM

RUBRICS = {
    "trainer": {
        "who": "the HUMAN SALES TRAINEE (lines marked TRAINEE) cold-calling a supplier to pitch the basic monthly plan and "
               "get a meeting. The SUPPLIER is an AI persona. Judge ONLY the trainee and quote ONLY TRAINEE lines.",
        # weights sum to 100; the call's goal (a meeting) and the pitch carry the most
        "criteria": {
            "opening": (10, "Greeted, introduced self and IndiaMART, asked if it is a good time, gave a one-line reason for calling."),
            "discovery": (20, "QUESTIONS THE TRAINEE ASKED about the supplier's business, current enquiries/lead sources and "
                              "past experience BEFORE pitching. Information the supplier volunteered unasked does not count."),
            "pitch": (20, "Explained the basic monthly plan simply and ACCURATELY (price, benefits, minimum period), linked to "
                          "what the supplier said; no invented programmes, numbers or promises (guaranteed orders, 100%). "
                          "With a supplier who has no time, a one-line value hook plus deferring details to the meeting "
                          "is the right pitch."),
            "objection_handling": (20, "Acknowledged the objection, asked why, answered with relevant value; did not argue, "
                                       "dodge the price, or hand out discounts."),
            "meeting_ask": (20, "Clearly asked for a meeting or follow-up with a SPECIFIC day/time and confirmed it."),
            "communication": (10, "Short turns, listened, did not talk over the supplier, polite, matched their language, "
                                  "no jargon left unexplained."),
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
    # In a role-play "user"/"assistant" is ambiguous: a judge quoted the SUPPLIER's line as the trainee's evidence.
    names = {"user": "TRAINEE", "assistant": "SUPPLIER"} if rec["mode"] == "trainer" else {}
    lines = []
    for t in rec["transcript"]:
        mm, ss = divmod(int(t["t_start"]), 60)
        flag = " [interrupted]" if t.get("interrupted") else ""
        lines.append(f"[{mm:02d}:{ss:02d}] {names.get(t['role'], t['role'])}: {t['text']}{flag}")
    return "\n".join(lines)


def check_evidence(rec: dict, scores: dict) -> list[str]:
    """Criteria whose quoted evidence is not the trainee's own words (LLM judges misattribute quotes)."""
    from rapidfuzz import fuzz
    trainee = [t["text"] for t in rec["transcript"] if t["role"] == "user"]
    supplier = [t["text"] for t in rec["transcript"] if t["role"] != "user"]
    bad = []
    for k, v in scores.items():
        q = re.sub(r"^\s*\[\d+:\d+\]\s*(TRAINEE|SUPPLIER|user|assistant)?:?\s*", "", (v or {}).get("evidence") or "").strip()
        if len(q) < 6 or q.lower() == "absent":
            continue
        best_t = max((fuzz.partial_ratio(q, x) for x in trainee), default=0)
        best_s = max((fuzz.partial_ratio(q, x) for x in supplier), default=0)
        if best_s > best_t and best_s >= 80:
            bad.append(k)
    return bad


def _criteria(mode: str) -> dict[str, tuple[int, str]]:
    c = RUBRICS[mode]["criteria"]
    return {k: (v if isinstance(v, tuple) else (100 // len(c), v)) for k, v in c.items()}


def weighted_overall(mode: str, scores: dict) -> int | None:
    """Overall = weighted mean of the 1-5 criterion scores, on 0-100. Computed here, not chosen by the LLM, so the
    same rubric scores always give the same overall (judges are inconsistent at picking a single number)."""
    crit = _criteria(mode)
    got = [(w, scores[k]["score"]) for k, (w, _) in crit.items() if isinstance(scores.get(k), dict)
           and isinstance(scores[k].get("score"), (int, float))]
    if not got:
        return None
    return round(sum(w * (s - 1) / 4 for w, s in got) / sum(w for w, _ in got) * 100)


async def judge(llm: LLM, rec: dict) -> dict:
    rubric = RUBRICS[rec["mode"]]
    crit = "\n".join(f"- {k} (weight {w}): {d}" for k, (w, d) in _criteria(rec["mode"]).items())
    hidden = ""
    if rec["mode"] == "trainer":
        from app.agent.knowledge import plan_text
        sp = speech_metrics.compute(rec)
        hidden = (f"\nSupplier persona: {rec['context'].get('name')} ({rec['context'].get('label')}). "
                  f"HIDDEN info the trainee had to uncover: {json.dumps(rec['context']['hidden'], ensure_ascii=False)}"
                  f"\nTHE PLAN (facts the trainee should state correctly): {plan_text()}"
                  f"\nMEASURED SPEECH (use these numbers in your feedback): trainee talk share "
                  f"{sp.get('human_talk_ratio')}, longest trainee monologue {sp.get('longest_monologue_s')} s, "
                  f"questions asked by trainee {sp.get('human_questions')}, interruptions by trainee {sp.get('barge_ins')}."
                  f"\nCall outcome from the persona: {rec.get('slots', {}).get('outcome')}."
                  f"\nWrite feedback TO the trainee (\"you\"), in simple English. Quote the TRAINEE's words as evidence.")
    msgs = [
        {"role": "system", "content": f"""You are a strict, fair sales-call QA auditor for IndiaMART. Evaluate {rubric['who']}
Score each criterion 1-5 (5 = excellent, good enough to use as a training example). If a criterion's situation never
arose (e.g. the supplier raised no objection), give score null and say "not applicable". Be strict: booking a meeting
with poor technique still earns low criterion scores. Every score needs EVIDENCE: a short exact quote (at most 12 words) with its [mm:ss] timestamp
from the transcript, or "absent" if the behaviour never happened. Be specific and actionable, in simple English.{hidden}

CRITERIA:
{crit}

Return JSON:
{{"scores": {{"<criterion>": {{"score": 1-5 or null, "evidence": "[mm:ss] quote", "comment": "one sentence"}}}},
  "overall": 0-100, "outcome": "meeting_booked|follow_up|hung_up|stalled|converted|next_step_booked|lost|qualified|partially_qualified|escalated",
  "strengths": ["..."], "improvements": [{{"at": "mm:ss", "instead_of": "...", "try": "..."}}],
  "missed_opportunities": ["..."], "summary": "2 sentences",
  "next_practice": "one specific thing to practise on the next call"}}
Give at most 3 improvements, the most important first, each anchored to a moment in the call."""},
        {"role": "user", "content": f"Final structured state: {json.dumps(rec['slots'], ensure_ascii=False)}\n\nTRANSCRIPT:\n{_fmt_transcript(rec)}"},
    ]
    # no reasoning mode: on Sarvam-105b it made this call time out (153 s) while reasoning-off returns in ~6 s;
    # temperature 0 so the same call gets the same feedback
    out = await llm.complete_json(msgs, max_tokens=6000, reasoning=None, temperature=0.0)
    # scores from different evaluator models are not comparable (same call: Groq 3 and 6, Sarvam 18), so every
    # scorecard records which model produced it and is marked provisional when a fallback did
    members = getattr(llm, "members", None)
    out["evaluator"] = getattr(llm, "last_used", None) or getattr(llm, "name", None)
    out["provisional"] = bool(members) and out["evaluator"] != members[0].name
    for k, v in list((out.get("scores") or {}).items()):
        if not isinstance(v, dict):                             # judge sometimes flattens {"score": 4} to 4 or "4"
            v = {"score": v, "evidence": "", "comment": ""}
        if isinstance(v.get("score"), str):                     # "4", "4/5", "not applicable"
            m = re.match(r"\s*(\d)", v["score"])
            v["score"] = int(m.group(1)) if m else None
        out["scores"][k] = v
    if rec["mode"] == "trainer":
        # discovery is about the trainee's questions: none asked -> at most 2/5, whatever the judge thought
        sp = speech_metrics.compute(rec)
        d = (out.get("scores") or {}).get("discovery")
        if isinstance(d, dict) and isinstance(d.get("score"), (int, float)) and not sp.get("human_questions") and d["score"] > 2:
            d["score"], d["comment"] = 2, (d.get("comment") or "") + " (Capped at 2: you asked no questions.)"
    for v in (out.get("scores") or {}).values():
        if isinstance(v.get("score"), (int, float)):
            v["score"] = max(1, min(5, round(v["score"])))
    if rec["mode"] == "trainer":
        bad = check_evidence(rec, out.get("scores") or {})
        if bad:
            # one targeted retry: re-score only those criteria, quoting the trainee
            fix = await llm.complete_json(msgs + [
                {"role": "assistant", "content": json.dumps({"scores": {k: out["scores"][k] for k in bad}}, ensure_ascii=False)},
                {"role": "user", "content": f"These criteria quoted SUPPLIER lines as evidence: {', '.join(bad)}. Re-score ONLY "
                                            "them, judging the trainee and quoting ONLY TRAINEE lines (or \"absent\"). "
                                            'Return JSON {"scores": {...}}.'}],
                max_tokens=1500, reasoning=None, temperature=0.0)
            for k, v in ((fix or {}).get("scores") or {}).items():
                if k in bad and isinstance(v, dict) and isinstance(v.get("score"), (int, float)):
                    v["score"] = max(1, min(5, round(v["score"])))
                    out["scores"][k] = v
            bad = check_evidence(rec, out.get("scores") or {})
        out["evidence_misattributed"] = bad
    w = weighted_overall(rec["mode"], out.get("scores") or {})
    if w is not None:
        out["llm_overall"], out["overall"] = out.get("overall"), w
    return out


async def hidden_info_check(llm: LLM, rec: dict) -> dict:
    """Focused check (a field buried in the big scorecard JSON was answered 'missed' even when the supplier had said
    it): for each hidden fact, did the supplier say it, and was it in reply to a trainee question?"""
    h = rec["context"]["hidden"]
    pairs, prev = [], ""
    for t in rec["transcript"]:
        if t["role"] == "user":
            prev = t["text"]
        elif t["text"]:
            pairs.append(f"TRAINEE: {prev or '-'}\nSUPPLIER: {t['text']}")
    msgs = [{"role": "system", "content":
             "You check a sales practice call. For each FACT, decide whether the SUPPLIER expressed it at any point "
             "(any wording or language counts, including Hindi), and if so whether the TRAINEE line right before was a "
             "question that invited it (about their business, enquiries, past experience or worries). "
             'Return JSON {"hidden_objection": {"said": bool, "asked": bool}, "real_need": {"said": bool, "asked": bool}}.'},
            {"role": "user", "content": f"FACT hidden_objection: {h['hidden_objection']}\nFACT real_need: {h['real_need']}\n\n"
                                        + "\n\n".join(pairs)}]
    out = await llm.complete_json(msgs, max_tokens=300, reasoning=None, temperature=0.0)
    how = {}
    for k in ("hidden_objection", "real_need"):
        v = out.get(k) or {}
        how[k] = "uncovered" if v.get("said") and v.get("asked") else "volunteered" if v.get("said") else "missed"
    return how


async def build(llm: LLM, rec: dict) -> dict:
    card = {"call_id": rec["call_id"], "mode": rec["mode"], "ai_role": rec.get("ai_role", "agent"),
            "slots": rec.get("slots"), "speech": speech_metrics.compute(rec)}
    try:
        card["judge"] = await judge(llm, rec)
    except Exception as e:
        card["judge"] = {"error": str(e)[:300]}
    card["followup"] = followup.draft(rec)
    if rec["mode"] == "trainer":
        card["followup"] = None                     # no WhatsApp lead in a practice call
        card["hidden_reveal"] = {
            "persona": rec["context"]["name"], "label": rec["context"].get("label"), **rec["context"]["hidden"],
            "outcome": rec["slots"].get("outcome"),
            "uncovered": {k: rec["slots"].get(k) for k in ("hidden_objection_uncovered", "real_need_uncovered",
                                                           "plan_pitched", "meeting_asked")},
        }
        card["weights"] = {k: w for k, (w, _) in _criteria("trainer").items()}
        try:
            card["hidden_reveal"]["how"] = await hidden_info_check(llm, rec)
        except Exception as e:
            card["hidden_reveal"]["how"] = {}
            card["hidden_reveal"]["how_error"] = str(e)[:200]
    return card
