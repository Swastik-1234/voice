"""Deterministic quality rules for one agent turn.

Every rule encodes a failure we actually saw in live calls or gym runs. Used to
  - filter SFT data (only clean teacher turns are imitated),
  - pick DPO "rejected" samples (student outputs that break rules),
  - report violation rates per model in the eval.
"""
from __future__ import annotations

import re

from app.agent.entities import extract_quantities, same_quantity

TAG_RE = re.compile(r"\[\[([A-Z_]+)\]\]")
VALID_TAGS = {"HANDOFF", "WHATSAPP", "END_CALL", "CALLBACK"}


def _spoken(text: str) -> str:
    return TAG_RE.sub("", text).strip()


def _sim(a: str, b: str) -> float:
    from rapidfuzz import fuzz
    return fuzz.ratio(a.lower(), b.lower()) / 100


def check_turn(output: str, hints: str = "", turn_index: int = 1, mode: str = "buyer_qualification",
               prev_reply: str = "") -> list[str]:
    v = []
    spoken = _spoken(output)
    words = spoken.split()
    if not spoken and not TAG_RE.search(output):
        v.append("empty")
    if re.search(r"[*#`]|^\s*[-•]\s", spoken, re.M):
        v.append("markdown")
    if re.search(r"</?[a-z_]+>|<\|[a-z_]+\|>", output):      # leaked special tokens: <tool_call>, <|im_end|>, <think>
        v.append("special_token_leak")
    if re.match(r"\s*(the (user|caller|buyer)|user:|assistant:|note:|summary:|\()", spoken, re.I):
        v.append("narration")
    if len(words) > 35:
        v.append("too_long")
    if spoken.count("?") > 2:
        v.append("too_many_questions")
    if turn_index > 0 and re.search(r"\b(namaste|main asha|asha bol rahi)\b", spoken, re.I):
        v.append("re_greeting")
    if any(t not in VALID_TAGS for t in TAG_RE.findall(output)):
        v.append("bad_tag")
    if mode == "buyer_qualification" and re.search(r"(₹|rs\.?\s*\d|\d+\s*(rupees|rupaye|रुपये))", spoken, re.I):
        v.append("quoted_price")
    if re.search(r"\bas an ai\b|\blanguage model\b", spoken, re.I):
        v.append("broke_character")
    # read-back must use the number the hint parsed, never a different one
    m = re.search(r"Parsed quantity: ([\d.]+) (\w+)", hints)
    if m:
        hinted = {"value": float(m.group(1)), "unit": m.group(2)}
        said = [q for q in extract_quantities(spoken) if q["unit"]]
        if said and not any(same_quantity(q, hinted) for q in said):
            v.append("wrong_readback")
    if "NO UNIT" in hints and not re.search(r"\b(unit|kg|kilo|piece|meter|litre|ton|bag|box|किलो|पीस)\b", spoken, re.I):
        v.append("ignored_missing_unit")
    if m and not [q for q in extract_quantities(spoken)]:
        v.append("missing_readback")               # heard a quantity but didn't confirm it back
    if prev_reply and spoken and _sim(spoken, _spoken(prev_reply)) > 0.85:
        v.append("repeats_previous")               # looping on the same sentence
    closing = bool(TAG_RE.search(output)) or re.search(r"(dhanyavaad|dhanyawad|shukriya|धन्यवाद|शुक्रिया)", spoken, re.I)
    if mode == "buyer_qualification" and spoken and "?" not in spoken and not closing:
        v.append("stalls")                         # neither asks anything nor closes: call loses momentum
    if "CONFLICT:" in hints and "?" not in spoken:
        v.append("ignored_conflict")
    if "WARNING:" in hints and "confused" in hints and "?" not in spoken:
        v.append("ignored_confusable")
    return v
