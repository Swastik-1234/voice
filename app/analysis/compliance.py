"""Compliance helpers: PII redaction before anything is stored, and the outbound calling-window policy.

Indian B2B calling rules (TRAI / DPDP practice): no promotional calls outside 09:30-20:30, honour DND and opt-outs,
and don't retain personal identifiers you don't need. Transcripts are redacted BEFORE they are written to disk,
so recordings-derived data never holds phone numbers, emails, PAN, GSTIN or Aadhaar numbers in clear text.
Quantities are safe: only long digit runs (>= 10) are treated as phone/ID numbers.
"""
from __future__ import annotations

import re
from datetime import datetime, time

PATTERNS = [
    ("PHONE", re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("GSTIN", re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("AADHAAR", re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
]

# Numbers SPOKEN digit by digit ("7 7 3 5 1 6 4 4 2 1", "6 double 4 2 1") or read back in groups with any dash
# ("773‑516‑442‑1", U+2011) slipped past the patterns above and reached disk in a live call. Any stretch of digits,
# separators and double/triple words holding >= 10 digits is treated as a phone/ID number; quantities never get there.
_SEP = r"[\s,\-\u2010-\u2015]"          # no ".": decimals (timestamps, prices) are not phone numbers
_MULT = r"(?:double|triple|डबल|ट्रिपल)"
SPOKEN_NUMBER = re.compile(rf"(?:{_MULT}{_SEP}*)?\d(?:{_SEP}*(?:{_MULT}{_SEP}*)?\d)+", re.I)


DICTATED = re.compile(r"(?<![\d.])\d(?:[\s,\-\u2010-\u2015]+\d){4,}(?![\d.])")


def _digit_count(span: str) -> int:
    n, mult = 0, 1
    for tok in re.findall(rf"{_MULT}|\d", span, re.I):
        if tok.isdigit():
            n, mult = n + mult, 1
        else:
            mult = 3 if tok.lower() in ("triple", "ट्रिपल") else 2
    return n


def _redact_spoken(text: str) -> tuple[str, bool]:
    hit = False

    def sub(m):
        nonlocal hit
        n = _digit_count(m.group(0))
        if n >= 10 or (n >= 5 and re.search(_MULT, m.group(0), re.I)):   # "6 double 4 2 1": dictation
            hit = True
            return "[PHONE]"
        return m.group(0)
    return SPOKEN_NUMBER.sub(sub, text), hit

CALLING_WINDOW = (time(9, 30), time(20, 30))


def redact(text: str) -> tuple[str, list[str]]:
    found = []
    for label, rx in PATTERNS:
        if rx.search(text):
            found.append(label)
            text = rx.sub(f"[{label}]", text)
    text, spoken = _redact_spoken(text)
    # five or more single digits spoken one by one = a dictated number (or a piece of one); quantities never sound so
    text, n = DICTATED.subn("[PHONE]", text)
    spoken = spoken or n > 0
    if spoken and "PHONE" not in found:
        found.append("PHONE")
    return text, found


def redact_record(rec: dict) -> dict:
    """In-place redaction of every stored text field of a call record."""
    hits = set()
    for t in rec.get("transcript", []):
        t["text"], f = redact(t["text"])
        hits.update(f)
        for w in t.get("words", []):
            for k in ("word", "punctuated_word"):
                if k in w:
                    w[k], f2 = redact(str(w[k]))
                    hits.update(f2)
                    if f and re.fullmatch(r"\W*\d+\W*", str(w[k])):
                        w[k] = "#"          # the turn held a number spoken digit by digit: drop its digit words too
    # a number dictated in pieces across turns ("7 7 3 5 1" ... "6 double 4 2 1"): join digit runs of nearby caller turns
    users = [t for t in rec.get("transcript", []) if t.get("role") == "user"]
    for a_, b_ in zip(users, users[1:]):
        ra = [m for m in SPOKEN_NUMBER.finditer(a_["text"]) if _digit_count(m.group(0)) >= 3]
        rb = [m for m in SPOKEN_NUMBER.finditer(b_["text"]) if _digit_count(m.group(0)) >= 3]
        na = 5 if "[PHONE]" in a_["text"] else (_digit_count(ra[-1].group(0)) if ra else 0)
        nb = 5 if "[PHONE]" in b_["text"] else (_digit_count(rb[0].group(0)) if rb else 0)
        if (ra or rb) and na + nb >= 10:
            if ra:
                a_["text"] = a_["text"][:ra[-1].start()] + "[PHONE]" + a_["text"][ra[-1].end():]
            if rb:
                b_["text"] = b_["text"][:rb[0].start()] + "[PHONE]" + b_["text"][rb[0].end():]
            for t in (a_, b_):
                for w in t.get("words", []):
                    for k in ("word", "punctuated_word"):
                        if k in w and re.fullmatch(r"\W*(\d+|double|triple)\W*", str(w[k]), re.I):
                            w[k] = "#"
            hits.add("PHONE")
    for e in rec.get("events", []):
        if isinstance(e.get("detail"), str):
            e["detail"], f = redact(e["detail"])
            hits.update(f)
    rec["pii_redacted"] = sorted(hits)
    return rec


def within_calling_window(now: datetime | None = None) -> bool:
    t = (now or datetime.now()).time()
    return CALLING_WINDOW[0] <= t <= CALLING_WINDOW[1]
