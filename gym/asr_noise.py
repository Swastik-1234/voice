"""A text-level "ASR noise channel" calibrated on errors we observed from Deepgram on live calls.

Running thousands of full voice calls is slow and costly; corrupting the caller's text with the SAME
kinds of errors lets the gym test whether the agent's confirmation behaviour catches them.
Observed live (data/calls): "ढाई हज़ार meter" -> "3,000 meter" and -> "20,000 meter"; "Indore" -> "indoor".
"""
from __future__ import annotations

import random
import re

from app.agent.entities import extract_quantities
from app.agent.knowledge import CONFUSABLE

CITY_MISHEARS = {"Indore": "indoor", "Pune": "phone", "Surat": "Surat ki", "Nagpur": "naagpur", "Jaipur": "Jaypur",
                 "Ludhiana": "Ludhiyana", "Rajkot": "Raj court", "Kanpur": "kan pur", "Noida": "Noida ya"}
PRODUCT_SWAPS = {}
for a, b in CONFUSABLE:
    PRODUCT_SWAPS[a.split()[0].lower()] = b.split()[0]
    PRODUCT_SWAPS[b.split()[0].lower()] = a.split()[0]


def _wrong_number(v: float, rng: random.Random) -> float:
    choices = [v * 10, v / 10 if v >= 100 else v * 2, round(v * 1.2, -1) or v + 5, v + 500 if v >= 1000 else v + 50,
               (v // 1000 + 1) * 1000 if v >= 1000 else v * 3]
    w = rng.choice(choices)
    return w if w != v else v * 10


def corrupt(text: str, rng: random.Random, p: float = 0.25) -> tuple[str, list[str]]:
    """Return (possibly corrupted text, list of applied error types)."""
    errors = []
    if rng.random() < p:
        qs = [q for q in extract_quantities(text) if q["value"] >= 2]
        if qs:
            q = qs[0]
            wrong = _wrong_number(q["value"], rng)
            text = text.replace(q["raw"], f"{wrong:,.0f}" + (f" {q['raw'].split()[-1]}" if q["unit"] else ""), 1)
            errors.append("quantity")
    if rng.random() < p:
        for good, bad in CITY_MISHEARS.items():
            if re.search(rf"\b{good}\b", text, re.I):
                text = re.sub(rf"\b{good}\b", bad, text, count=1, flags=re.I)
                errors.append("city")
                break
    if rng.random() < p * 0.6:
        for good, bad in PRODUCT_SWAPS.items():
            if re.search(rf"\b{good}\b", text, re.I):
                text = re.sub(rf"\b{good}\b", bad, text, count=1, flags=re.I)
                errors.append("product")
                break
    if rng.random() < p * 0.3:
        # flipped negation (Arth V2 taxonomy): "नहीं" heard as "हां" — on a read-back this confirms a wrong value
        flipped = re.sub(r"(?<![\u0900-\u097F\w])(नहीं|nahi|nahin)(?![\u0900-\u097F\w])",
                         lambda m: "हां" if m.group(1) == "नहीं" else "haan", text, count=1, flags=re.I)
        if flipped != text:
            text = flipped
            errors.append("flipped_negation")
    if rng.random() < p * 0.4:
        words = text.split()
        if len(words) > 4:
            del words[rng.randrange(len(words))]
            text = " ".join(words)
            errors.append("dropped_word")
    return text, errors
