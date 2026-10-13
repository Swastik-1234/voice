"""Generate (spoken text, target transcript) pairs for ASR fine-tuning on B2B buyer speech.

Spoken text  = what a TTS voice reads aloud: fully Devanagari, numbers as Hindi WORDS ("ढाई हज़ार").
Target label = what we want the ASR to output (Deepgram-style mixed script): Hindi in Devanagari,
               product/unit/city names in Latin, quantities as DIGITS ("2,500 meter PVC pipe").
Every row also stores the ground-truth entities, so we can score entity accuracy, not just WER.

    python -m training.asr.textgen --n 2000 --out data/asr
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from app.agent.entities import HINDI_1_99 as ONES  # single source of truth with the live parser


def hindi_number(n: int, rng: random.Random) -> str:
    """Spoken Hindi for n, using the colloquial forms Indians actually say: डेढ़ (1.5x), ढाई (2.5x),
    साढ़े (+0.5), and 'बारह सौ' style hundreds."""
    if n == 0:
        return "शून्य"
    for unit, word in ((100000, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        q = n / unit
        if 1 <= q < 100 and (q * 2).is_integer():
            if q == 1.5:
                return f"डेढ़ {word}"
            if q == 2.5:
                return f"ढाई {word}"
            if q.is_integer():
                return f"{ONES[int(q)]} {word}"
            return f"साढ़े {ONES[int(q)]} {word}"
    parts = []
    for unit, word in ((100000, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        if n >= unit:
            parts.append(f"{ONES[n // unit]} {word}")
            n %= unit
    if n:
        parts.append(ONES[n])
    return " ".join(parts)


# spoken (Devanagari, for TTS) -> written label (Latin, Deepgram style)
PRODUCTS = {"PVC pipe": "पीवीसी पाइप", "PPR pipe": "पीपीआर पाइप", "MS pipe": "एमएस पाइप", "SS pipe": "एसएस पाइप",
            "TMT bar": "टीएमटी बार", "cement": "सीमेंट", "capacitor": "कैपेसिटर", "air compressor": "एयर कंप्रेसर",
            "sewing machine": "सिलाई मशीन", "electrical wire": "इलेक्ट्रिकल वायर", "LED panel light": "एलईडी पैनल लाइट",
            "solar panel": "सोलर पैनल", "cotton fabric": "कॉटन फैब्रिक", "corrugated box": "कोरुगेटेड बॉक्स",
            "HDPE bag": "एचडीपीई बैग", "basmati rice": "बासमती चावल", "office chair": "ऑफिस चेयर", "CCTV camera": "सीसीटीवी कैमरा",
            "diesel generator": "डीज़ल जनरेटर", "turmeric powder": "हल्दी पाउडर"}
UNITS = {"kg": ["किलो"], "ton": ["टन"], "piece": ["पीस"], "meter": ["मीटर"], "litre": ["लीटर"], "bag": ["बैग", "बोरी"],
         "box": ["बॉक्स", "डिब्बे"], "quintal": ["क्विंटल"], "set": ["सेट"], "roll": ["रोल"]}
PRODUCT_UNITS = {"PVC pipe": ["meter", "piece"], "PPR pipe": ["meter"], "MS pipe": ["kg", "ton"], "SS pipe": ["kg", "meter"],
                 "TMT bar": ["ton", "kg"], "cement": ["bag", "ton"], "capacitor": ["piece"], "air compressor": ["piece"],
                 "sewing machine": ["piece"], "electrical wire": ["meter", "roll"], "LED panel light": ["piece", "box"],
                 "solar panel": ["piece"], "cotton fabric": ["meter", "kg"], "corrugated box": ["piece"],
                 "HDPE bag": ["piece", "kg"], "basmati rice": ["kg", "quintal", "ton"], "office chair": ["piece"],
                 "CCTV camera": ["piece", "set"], "diesel generator": ["piece"], "turmeric powder": ["kg"]}
CITIES = {"Indore": "इंदौर", "Ludhiana": "लुधियाना", "Surat": "सूरत", "Nagpur": "नागपुर", "Pune": "पुणे", "Delhi": "दिल्ली",
          "Mumbai": "मुंबई", "Ahmedabad": "अहमदाबाद", "Jaipur": "जयपुर", "Kanpur": "कानपुर", "Rajkot": "राजकोट",
          "Coimbatore": "कोयंबटूर", "Bhopal": "भोपाल", "Lucknow": "लखनऊ", "Noida": "नोएडा"}
QTY_POOL = [5, 10, 12, 15, 20, 25, 40, 50, 75, 100, 150, 200, 250, 300, 350, 450, 500, 750, 1000, 1200, 1500, 2000,
            2500, 3000, 3500, 4500, 5000, 7500, 10000, 15000, 25000, 50000, 100000, 150000]

TEMPLATES = [  # {q} quantity, {u} unit, {p} product, {c} city
    ("मुझे {q} {u} {p} चाहिए", "मुझे {Q} {U} {P} चाहिए"),
    ("{p} चाहिए, {q} {u}", "{P} चाहिए, {Q} {U}"),
    ("हाँ जी, {q} {u} चाहिए, {c} में डिलीवरी", "हाँ जी, {Q} {U} चाहिए, {C} में delivery"),
    ("नहीं नहीं, {q} {u}, उससे ज़्यादा नहीं", "नहीं नहीं, {Q} {U}, उससे ज़्यादा नहीं"),
    ("{c} के लिए {q} {u} {p} का रेट बताइए", "{C} के लिए {Q} {U} {P} का rate बताइए"),
    ("अभी {q} {u} लेंगे, बाद में और लेंगे", "अभी {Q} {U} लेंगे, बाद में और लेंगे"),
    ("सही है, {q} {u}, {c} में", "सही है, {Q} {U}, {C} में"),
    ("हमारी फैक्ट्री {c} में है, {q} {u} {p} लगेगा", "हमारी factory {C} में है, {Q} {U} {P} लगेगा"),
    ("{p} नहीं, {p2} चाहिए", "{P} नहीं, {P2} चाहिए"),
]
CONFUSABLE = [("PVC pipe", "PPR pipe"), ("capacitor", "air compressor"), ("MS pipe", "SS pipe")]


def make_row(rng: random.Random, i: int) -> dict:
    tpl_spoken, tpl_label = rng.choice(TEMPLATES)
    if "{p2}" in tpl_spoken:
        p, p2 = rng.choice(CONFUSABLE)
        if rng.random() < 0.5:
            p, p2 = p2, p
    else:
        p, p2 = rng.choice(list(PRODUCTS)), None
    unit = rng.choice(PRODUCT_UNITS[p])
    q = rng.choice(QTY_POOL)
    c = rng.choice(list(CITIES))
    spoken = tpl_spoken.format(q=hindi_number(q, rng), u=rng.choice(UNITS[unit]), p=PRODUCTS[p],
                               p2=PRODUCTS.get(p2, ""), c=CITIES[c])
    label = tpl_label.format(Q=f"{q:,}", U=unit, P=p, P2=p2 or "", C=c)
    ents = {"product": p2 or p if "{p" in tpl_spoken else None, "city": c if "{c}" in tpl_spoken else None,
            "quantity": {"value": q, "unit": unit} if "{q}" in tpl_spoken else None}
    return {"id": f"u{i:05d}", "spoken": spoken, "label": label, "entities": ents}


def main(n: int, n_test: int, out: Path, seed: int):
    rng = random.Random(seed)
    rows = [make_row(rng, i) for i in range(n + n_test)]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "utterances_train.jsonl", "w") as f:
        for r in rows[:n]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "utterances_test.jsonl", "w") as f:
        for r in rows[n:]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in rows[:4]:
        print(r["spoken"], " -> ", r["label"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--out", type=Path, default=Path("data/asr"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.n, a.n_test, a.out, a.seed)
