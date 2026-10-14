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

CALLING_WINDOW = (time(9, 30), time(20, 30))


def redact(text: str) -> tuple[str, list[str]]:
    found = []
    for label, rx in PATTERNS:
        if rx.search(text):
            found.append(label)
            text = rx.sub(f"[{label}]", text)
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
                    w[k], f = redact(str(w[k]))
                    hits.update(f)
    rec["pii_redacted"] = sorted(hits)
    return rec


def within_calling_window(now: datetime | None = None) -> bool:
    t = (now or datetime.now()).time()
    return CALLING_WINDOW[0] <= t <= CALLING_WINDOW[1]
