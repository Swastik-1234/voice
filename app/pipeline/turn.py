"""End-of-turn detection: "has the caller finished, or just paused?"

Pure silence timeouts either cut people off (too short) or feel sluggish (too long).
We make the silence budget depend on WHAT was said: a phrase that sounds unfinished in
Hinglish ("rate kya hai aur...", "chahiye toh...", "500...") earns a longer wait.
This is a cheap, explainable version of a semantic turn detector; a small trained
classifier (e.g. LiveKit/Pipecat turn models) is the drop-in upgrade.
"""
from __future__ import annotations

import re

from app.config import settings

# words that, when they END an utterance, usually mean "I'm not done yet"
_CONTINUATION_TAIL = {
    # Hindi / Hinglish (roman)
    "aur", "toh", "to", "ki", "ke", "ka", "ko", "matlab", "lekin", "par", "ya", "jo", "agar",
    "phir", "fir", "waise", "jaise", "kyunki", "mtlb", "haan", "na", "umm", "hmm", "uh", "um", "ek",
    # Devanagari (Deepgram returns Hindi in Devanagari)
    "और", "तो", "की", "के", "का", "को", "मतलब", "लेकिन", "पर", "या", "जो", "अगर", "फिर", "क्योंकि", "एक",
    # English
    "and", "but", "so", "or", "the", "a", "to", "for", "with", "like", "because", "of", "is",
}
_UNITS = r"(kg|kilo|kilogram|ton|tonne|piece|pieces|pcs|meter|metre|litre|liter|box|unit|units|quintal|dozen|bag|bags|किलो|टन|पीस|मीटर|लीटर)"


def is_probably_incomplete(text: str) -> bool:
    t = text.strip().lower()
    if not t:
        return True
    if t.endswith(("...", ",", "-")):
        return True
    last = re.sub(r"[^\wऀ-ॿ]", " ", t).split()
    if not last:
        return True
    tail = last[-1]
    if tail in _CONTINUATION_TAIL:
        return True
    # a quantity with no unit yet ("mujhe 500") -> caller is probably about to say "kg"/"piece"
    if re.fullmatch(r"\d+([.,]\d+)?", tail) and not re.search(_UNITS + r"\s*$", t):
        return True
    return False


def silence_budget_ms(text: str, ctx: str = "", human_is_pitching: bool = False) -> int:
    """Silence to wait before replying. The trained detector (turn_model) decides when it is confident, given what
    the agent just asked; otherwise the rule above. It can only shorten the wait on clear answers ("हां" to a
    question, "बीस मीटर" to "कितने मीटर?") and lengthen it on clear mid-sentence pauses ("मुझे 500", "और")."""
    from app.pipeline.turn_model import p_done
    p = p_done(ctx, text) if settings.turn_model else None
    if human_is_pitching:
        # practice calls: the HUMAN is the salesperson, pausing between sentences of a pitch. Never reply faster
        # than usual (the detector was trained on short caller answers); only wait longer on "और…"/"तो…".
        if p is not None and p <= 0.10 or is_probably_incomplete(text):
            return settings.endpoint_silence_incomplete_ms
        if text.rstrip().endswith("?") and p is not None and p >= 0.85:
            return settings.endpoint_silence_question_ms     # a finished question is a clear hand-over
        return settings.endpoint_silence_pitch_ms
    if p is not None and p >= 0.85:
        return settings.endpoint_silence_confident_ms
    if p is not None and p <= 0.10:
        return settings.endpoint_silence_incomplete_ms
    return settings.endpoint_silence_incomplete_ms if is_probably_incomplete(text) else settings.endpoint_silence_ms
