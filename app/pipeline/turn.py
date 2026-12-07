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


_NUMBER_WORDS = {"एक", "दो", "तीन", "चार", "पांच", "पाँच", "छह", "छः", "सात", "आठ", "नौ", "दस", "बीस", "तीस", "पचास", "सौ",
                 "हज़ार", "हजार", "ek", "do", "teen", "char", "paanch", "das", "bees", "pachas", "sau", "hazaar", "hazar"}


def short_answer(text: str, ctx: str = "") -> bool:
    """A short reply right after a question ("2,", "मुंबई,", "lock stitch", "सही है") is a complete answer. The STT ends
    such a reply with a comma when the speaker simply trails off; that comma is not a sign of more to come (live call
    2026-12-07: "2," to "कितनी मशीनें चाहिए?" was held as mid-thought for 5 s, with a "हम्म, जी?" nudge)."""
    if "?" not in (ctx or "")[-120:]:
        return False
    w = re.sub(r"[^\wऀ-ॿ]", " ", (text or "").lower()).split()
    if not (0 < len(w) <= 3 and w[-1] not in _CONTINUATION_TAIL):
        return False
    t = (text or "").strip()
    if t.endswith((".", "?", "।", "!")):
        return True                                   # the STT closed the sentence: the speaker finished ("lock stitch.")
    asks_count = re.search(r"कितन|kitn|how many|how much|क्वांटिटी|quantity", ctx or "", re.I)
    if asks_count and all(re.fullmatch(r"[\d.,]+", x) or x in _NUMBER_WORDS for x in w):
        return True                                   # "2," to "कितनी मशीनें चाहिए?": the number IS the answer
    if settings.turn_model:
        # and the trained detector, reading it WITHOUT the trailing comma, agrees it is finished ("हमें" alone is not)
        from app.pipeline.turn_model import p_done
        p = p_done(ctx, text.rstrip(" ,-"))
        if p is not None and p < 0.5:
            return False
    return True


def hold_state(text: str, ctx: str = "") -> str | None:
    """"request" (the caller asked for a moment), "thinking" (holding the floor mid-thought) or None (no reason to
    wait). The trained 3-state model decides; the hesitation lexicon only names WHICH kind of hold it is, and is the
    fallback when no 3-state model is available."""
    from app.pipeline import hesitation
    from app.pipeline.turn_model import p_hold
    p = p_hold(ctx, text) if settings.turn_model else None
    if hesitation.ends_with(text, hesitation.TRAILING) and not hesitation.ends_with(text, hesitation.CLOSINGS):
        # a sentence that ENDS on "और / लेकिन / या / क्योंकि ..." continues, whatever came before it: a complete
        # answer + "और" scored done 0.80 because the agent's quantity question pulled the model towards DONE
        return "thinking"
    if _asks_for_time(text, hesitation):
        return "request"
    if short_answer(text, ctx):
        return None                                   # a direct answer to the question just asked: no hold
    if p is None:
        return hesitation.hold_signal(text)
    if _asks_for_time(text, hesitation):
        return "request"
    if p < 0.6:
        return None
    return "thinking"


def _asks_for_time(text: str, hesitation) -> bool:
    """A hold request counts only at the END of what was said ("…एक मिनट रुकिए"), not inside a finished sentence
    ("अरे रुकिए, मुझे यह इंदौर में चाहिए" waited 12 s for nothing in a live call)."""
    t = hesitation._norm(text)
    m = None
    for m in hesitation._HOLD_RX.finditer(t):
        pass
    return bool(m) and len(t[m.end():].split()) <= 1


_SENTENCE_END = re.compile(r"[.?!।]\s+")
# a sentence can never end here: "हो पा" / "कर पा" is a half verb (… पा रहा / पा रही)
_HALF_VERB = {"पा"}


def _p_done_turn(ctx: str, text: str):
    """The detector's P(done), judged on the whole turn AND on its last sentence, trusting the lower. A finished
    sentence early in a turn pulled the whole turn to "done": "हां, कम inquiries. और जो inquiry आ रही है वह भी"
    scored 0.96 and the agent answered 288 ms after "…convert नहीं हो पा" (live WebRTC call 2026-12-07). On 274
    live caller turns cut a few words after an earlier full stop, fast replies went 28.8% -> 3.3%; finished
    turns waited +15 ms on average."""
    from app.pipeline.turn_model import p_done
    p = p_done(ctx, text)
    parts = _SENTENCE_END.split(text.strip())
    if p is not None and len(parts) > 1 and len(parts[-1].split()) >= 2:
        q = p_done(ctx, parts[-1])
        if q is not None:
            p = min(p, q)
    return p


def silence_budget_ms(text: str, ctx: str = "", human_is_pitching: bool = False) -> int:
    """Silence to wait before replying. The trained detector (turn_model) decides when it is confident, given what
    the agent just asked; otherwise the rule above. It can only shorten the wait on clear answers ("हां" to a
    question, "बीस मीटर" to "कितने मीटर?") and lengthen it on clear mid-sentence pauses ("मुझे 500", "और")."""
    from app.pipeline.turn_model import p_done
    p = _p_done_turn(ctx, text) if settings.turn_model else None
    words = re.sub(r"[^\wऀ-ॿ]", " ", text or "").split()
    if words and words[-1] in _HALF_VERB:
        return settings.endpoint_silence_incomplete_ms
    if human_is_pitching:
        # practice calls: the HUMAN is the salesperson, pausing between sentences of a pitch. Never reply faster
        # than usual (the detector was trained on short caller answers); only wait longer on "और…"/"तो…".
        if p is not None and p <= 0.10 or is_probably_incomplete(text):
            return settings.endpoint_silence_incomplete_ms
        if text.rstrip().endswith("?") and p is not None and p >= 0.85:
            return settings.endpoint_silence_question_ms     # a finished question is a clear hand-over
        return settings.endpoint_silence_pitch_ms
    if short_answer(text, ctx):
        # judged without the trailing comma the STT added; never the long "incomplete" wait for it
        p2 = p_done(ctx, text.rstrip(" ,-")) if settings.turn_model else None
        return settings.endpoint_silence_confident_ms if p2 is not None and p2 >= 0.85 else settings.endpoint_silence_ms
    if p is not None and p >= 0.85:
        return settings.endpoint_silence_confident_ms
    if p is not None and p >= 0.80:                  # v4's operating point on real speech (RESULTS §24)
        return settings.endpoint_silence_ms
    if p is not None and p <= 0.10:
        return settings.endpoint_silence_incomplete_ms
    if is_probably_incomplete(text):
        return settings.endpoint_silence_incomplete_ms
    # unsure: real mid-sentence pauses were p50 0.54 s / p99 0.77 s (Gram Vaani phone speech), so 0.8 s covers 99%
    return settings.endpoint_silence_uncertain_ms if p is not None else settings.endpoint_silence_ms
