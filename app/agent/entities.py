"""Deterministic quantity + unit parsing for Hinglish / Devanagari / English.

IndiaMART names "misunderstood quantities" as a top failure of its voice bot. We never let the
LLM be the only thing that turns "dhai hazaar kilo" into a number: this parser is used by the
live state tracker, the post-call audit and the evals, so all three agree.
"""
from __future__ import annotations

import re

_NUM_WORDS = {
    # roman Hindi
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "paach": 5,
    "chhe": 6, "chhah": 6, "che": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11,
    "barah": 12, "baarah": 12, "pandrah": 15, "bees": 20, "pachchis": 25, "pachees": 25, "tees": 30,
    "chalis": 40, "chaalis": 40, "pachas": 50, "pachaas": 50, "saath": 60, "sattar": 70, "assi": 80,
    "nabbe": 90,
    # Devanagari
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5, "छह": 6, "छः": 6, "सात": 7, "आठ": 8,
    "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12, "पंद्रह": 15, "बीस": 20, "पच्चीस": 25, "तीस": 30,
    "चालीस": 40, "पचास": 50, "पंचास": 50, "साठ": 60, "सत्तर": 70, "अस्सी": 80, "नब्बे": 90,
    # English
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "twenty-five": 25, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
# full Devanagari 1-99 (index = value); Hindi has a unique word for every number below 100
HINDI_1_99 = ["", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ", "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह",
        "सोलह", "सत्रह", "अठारह", "उन्नीस", "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस",
        "अट्ठाईस", "उनतीस", "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस",
        "उनतालीस", "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस",
        "उनचास", "पचास", "इक्यावन", "बावन", "तिरेपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ", "साठ",
        "इकसठ", "बासठ", "तिरेसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर", "सत्तर", "इकहत्तर", "बहत्तर",
        "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी", "अस्सी", "इक्यासी", "बयासी",
        "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी", "नब्बे", "इक्यानवे", "बानवे", "तिरानवे",
        "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे"]
_NUM_WORDS.update({w: i for i, w in enumerate(HINDI_1_99) if w})
_NUM_WORDS.update({"पांच": 5, "छः": 6, "छे": 6, "पैंतालिस": 45})   # common spelling variants
_FRACTIONS = {"dedh": 1.5, "डेढ़": 1.5, "dhai": 2.5, "dhaai": 2.5, "ढाई": 2.5, "half": 0.5, "aadha": 0.5, "आधा": 0.5}
_PREFIX_MOD = {"sava": 0.25, "सवा": 0.25, "saadhe": 0.5, "sadhe": 0.5, "साढ़े": 0.5, "pone": -0.25, "पौने": -0.25}
_MULT = {"sau": 100, "सौ": 100, "hundred": 100, "hazaar": 1000, "hazar": 1000, "हज़ार": 1000,
         "हजार": 1000, "thousand": 1000, "k": 1000, "lakh": 100000, "lac": 100000, "लाख": 100000,
         "crore": 10**7, "करोड़": 10**7}

UNITS = {
    "kg": ["kg", "kgs", "kilo", "kilos", "kilogram", "kilograms", "किलो", "किलोग्राम"],
    "tonne": ["ton", "tons", "tonne", "tonnes", "mt", "टन"],
    "quintal": ["quintal", "quintals", "क्विंटल"],
    "gram": ["gram", "grams", "gm", "g", "ग्राम"],
    "piece": ["piece", "pieces", "pcs", "pc", "nos", "units", "unit", "पीस", "नग",
              "machine", "machines", "मशीन", "मशीनें", "मशीनों"],      # "पाँच मशीन": machines are counted in pieces
    "dozen": ["dozen", "दर्जन"],
    "meter": ["meter", "meters", "metre", "metres", "mtr", "m", "मीटर"],
    "feet": ["feet", "foot", "ft", "फीट"],
    "litre": ["litre", "litres", "liter", "liters", "ltr", "l", "लीटर"],
    "box": ["box", "boxes", "carton", "cartons", "डिब्बा"],
    "bag": ["bag", "bags", "bori", "बोरी", "बैग"],
    "roll": ["roll", "rolls", "रोल"],
    "set": ["set", "sets", "सेट"],
    "sqft": ["sqft", "sq ft", "square feet"],
}
_UNIT_LOOKUP = {alias: canon for canon, aliases in UNITS.items() for alias in aliases}
# for comparing "2 tonne" vs "2000 kg" in the audit
_BASE = {"kg": ("kg", 1), "tonne": ("kg", 1000), "quintal": ("kg", 100), "gram": ("kg", 0.001),
         "piece": ("piece", 1), "dozen": ("piece", 12), "meter": ("meter", 1), "feet": ("meter", 0.3048)}

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[\wऀ-ॿ\-]+", re.UNICODE)


def _adds(current: float, x: float) -> bool:
    """Can x follow `current` inside ONE spoken number? Only into its empty lower places: "twenty five", "दो सौ
    पचास", "1000 500" (after a multiplier current is 0). "35 35" or "35 तीस" is two numbers (a live call read
    "35, 35. तीस." as 100 and the grounding guard then refused the caller's real quantity)."""
    if current == 0:
        return True
    if x >= current or current != int(current) or x != int(x):
        return False
    place = 10 ** len(str(int(x)))
    return int(current) % place == 0


def _words_to_number(tokens: list[str]) -> tuple[float | None, int]:
    """Parse a number starting at tokens[0]. Returns (value, tokens_consumed)."""
    total, current, i, seen = 0.0, 0.0, 0, False
    mod = 0.0
    while i < len(tokens):
        t = tokens[i].lower()
        if re.fullmatch(r"\d+(?:,\d{2,3})*(?:\.\d+)?", t):
            x = float(t.replace(",", ""))
            if seen and not _adds(current, x):            # "35 35", "35 तीस": a repeat or a correction, not one number
                break
            current += x
            seen = True
        elif t in _NUM_WORDS:
            if seen and not _adds(current, _NUM_WORDS[t]):
                break
            current += _NUM_WORDS[t]
            seen = True
        elif t in _FRACTIONS:
            current += _FRACTIONS[t]
            seen = True
        elif t in _PREFIX_MOD and not seen:
            mod = _PREFIX_MOD[t]
        elif t in _MULT and (seen or mod or i == 0):   # a bare "सौ machine" / "hazaar piece" = 1 x multiplier
            base = current if current else 1
            base += mod
            mod = 0.0
            if _MULT[t] >= 1000:
                total += base * _MULT[t]
                current = 0.0
            else:
                current = base * _MULT[t]
            seen = True
        else:
            break
        i += 1
    if not seen:
        return None, 0
    return total + current + mod, i


_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Nukta letters (ज़ फ़ ड़ ...) exist both precomposed (U+095B) and as letter + U+093C; STT engines emit either.
# NFC maps both to the same sequence, so normalise the input AND the vocabulary.
import unicodedata as _ud
_nfc = lambda s: _ud.normalize("NFC", s)
_NUM_WORDS = {_nfc(k): v for k, v in _NUM_WORDS.items()}
_FRACTIONS = {_nfc(k): v for k, v in _FRACTIONS.items()}
_PREFIX_MOD = {_nfc(k): v for k, v in _PREFIX_MOD.items()}
_MULT = {_nfc(k): v for k, v in _MULT.items()}
_UNIT_LOOKUP = {_nfc(k): v for k, v in _UNIT_LOOKUP.items()}


def extract_quantities(text: str) -> list[dict]:
    """All "<number> <unit>" mentions, e.g. 'dhai hazaar kilo' -> {'value': 2500, 'unit': 'kg'}."""
    # a comma / full stop / danda followed by a space ends a number ("35, 35. तीस." is three mentions); "2,500" and
    # "2.5" have no space after the mark and stay whole
    toks = []
    for chunk in re.split(r"[,.;!?।|](?=\s|$)", _nfc(text).translate(_DEVANAGARI_DIGITS)):
        toks += _TOKEN.findall(chunk) + ["\x00"]           # \x00: a boundary no number crosses
    out, i = [], 0
    while i < len(toks):
        val, n = _words_to_number(toks[i:])
        if val is None:
            i += 1
            continue
        unit = None
        if i + n < len(toks):
            unit = _UNIT_LOOKUP.get(toks[i + n].lower())
            if unit is None and i + n + 1 < len(toks):          # "sq ft"
                unit = _UNIT_LOOKUP.get(f"{toks[i+n]} {toks[i+n+1]}".lower())
        out.append({"value": val, "unit": unit, "raw": " ".join(toks[i:i + n + (1 if unit else 0)])})
        i += n + (1 if unit else 0)
    return out


_RANGE_SEP = {"से", "se", "to", "या", "ya", "or", "तक", "tak", "से लेकर", "लेकर", "-", "–", "around", "लगभग"}


def extract_range(text: str) -> dict | None:
    """'100 से 200 किलो' / '100-200 kg' / 'पाँच छह पीस' -> {'value': 100, 'max': 200, 'unit': 'kg'}: two numbers joined
    only by a range word (or nothing), the second larger. A buyer who gives a range has not given one number:
    collapsing it to either end is a wrong lead."""
    t = _nfc(re.sub(r"(\d)\s*[-–]\s*(\d)", r"\1 से \2", text)).translate(_DEVANAGARI_DIGITS)
    qs = extract_quantities(t)
    pos = 0
    spans = []
    for q in qs:
        i = t.find(q["raw"].split()[0], pos)
        if i < 0:
            return None
        spans.append((i, i + len(q["raw"])))
        pos = i + 1
    for k in range(len(qs) - 1):
        a, b = qs[k], qs[k + 1]
        gap = t[spans[k][1]:spans[k + 1][0]].strip(" ,").lower()
        joined = not gap or gap in _RANGE_SEP or all(w in _RANGE_SEP for w in gap.split())
        if joined and b["value"] > a["value"] and (not a["unit"] or not b["unit"] or a["unit"] == b["unit"]):
            return {"value": a["value"], "max": b["value"], "unit": b["unit"] or a["unit"]}
    return None


def to_base(value: float, unit: str | None) -> tuple[float, str | None]:
    if unit in _BASE:
        b, f = _BASE[unit]
        return value * f, b
    return value, unit


def norm_unit(u: str | None) -> str | None:
    """'pieces' / 'pcs' / 'पीस' -> 'piece'; unknown strings pass through lower-cased."""
    if not u:
        return None
    u = str(u).strip().lower()
    return _UNIT_LOOKUP.get(u, u)


def same_quantity(a: dict | None, b: dict | None, tol: float = 0.01) -> bool:
    if not a or not b or a.get("value") is None or b.get("value") is None:
        return False
    try:
        va, ua = to_base(float(a["value"]), norm_unit(a.get("unit")))
        vb, ub = to_base(float(b["value"]), norm_unit(b.get("unit")))
    except (TypeError, ValueError):
        return False
    if ua and ub and ua != ub:
        return False
    return abs(va - vb) <= tol * max(abs(va), abs(vb), 1)


def collapse_repeats(text: str, max_run: int = 2) -> str:
    """Whisper-family decoders can loop on short/noisy audio ("चाहिए, चाहिए, चाहिए, चाहिए"). Keep at most
    `max_run` consecutive copies of the same word (punctuation ignored for the comparison)."""
    out, prev, run = [], None, 0
    for w in text.split():
        key = re.sub(r"[^\w\u0900-\u097F]", "", w).lower()
        run = run + 1 if key and key == prev else 1
        prev = key
        if run <= max_run:
            out.append(w)
    return " ".join(out)
