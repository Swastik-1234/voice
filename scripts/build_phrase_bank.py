"""Build app/agent/phrase_bank.json: real-sounding Hinglish caller lines per reaction type, for the supplier personas.

Source: ankitdhiman/colloquial-hinglish-conversations (BFSI customer turns; licence not stated -> prototype use only).
An LLM (Groq, free tier) labels each customer line with a reaction type and whether it would fit a small B2B supplier
(no bank/loan/insurance words). The personas get a few examples as STYLE guidance: how people really push back
("arre yaar, abhi time nahi hai"), not what to say.

usage: python scripts/build_phrase_bank.py
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, ".")
from app.providers.llm_openai import chain  # noqa: E402

SRC = Path("data/external/colloquial_hinglish.jsonl")
OUT = Path("app/agent/phrase_bank.json")
TYPES = {
    "busy_dismissive": "no time, not interested, brushing the caller off",
    "price": "cost, discounts, 'too expensive', comparing prices",
    "distrust": "suspicion, scam fear, bad past experience, anger at repeated calls",
    "confused": "doesn't understand terms or the process, nervous about money/online steps",
    "curious": "specific, practical questions about how it works, proof, timelines",
}
PROMPT = f"""Label each customer line from an Indian sales call.
type: one of {list(TYPES)} or "other". Meanings: {json.dumps(TYPES)}
b2b_ok: true only if the line contains NO banking/loan/insurance/card/EMI/KYC/policy words, so a small business owner
could say it about any paid service.
Return JSON {{"labels": [{{"i": <index>, "type": "...", "b2b_ok": true/false}}, ...]}} for every line."""


async def main():
    lines = [json.loads(l)[0]["content"].strip() for l in open(SRC)]
    llm = chain("groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-120b", max_retries=6)
    labels: dict[int, dict] = {}
    for start in range(0, len(lines), 40):
        batch = {i: lines[i] for i in range(start, min(start + 40, len(lines)))}
        try:
            out = await llm.complete_json([{"role": "system", "content": PROMPT},
                                           {"role": "user", "content": json.dumps(batch, ensure_ascii=False)}],
                                          max_tokens=2500, reasoning=None)
            for x in out.get("labels", []):
                if isinstance(x, dict) and int(x.get("i", -1)) in batch:
                    labels[int(x["i"])] = x
        except Exception as e:
            print("batch failed", start, str(e)[:100])
        print(f"{min(start + 40, len(lines))}/{len(lines)} labelled", flush=True)
    random.seed(0)
    bank = {}
    for t in TYPES:
        pool = [lines[i] for i, x in labels.items() if x.get("type") == t and x.get("b2b_ok")
                and 3 <= len(lines[i].split()) <= 18]
        random.shuffle(pool)
        bank[t] = pool[:12]
        print(t, len(pool), "candidates")
    OUT.write_text(json.dumps({"source": "ankitdhiman/colloquial-hinglish-conversations (licence not stated; prototype use)",
                               "examples": bank}, ensure_ascii=False, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    asyncio.run(main())
