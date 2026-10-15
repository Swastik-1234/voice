"""Score Deepgram nova-3 (our production STT, with the same keyterm boosting as live calls) on the ASR
test set, with exactly the metrics the Kaggle Whisper job uses."""
import asyncio, json, sys
from pathlib import Path
import httpx, jiwer
sys.path.insert(0, ".")
from app.agent.entities import extract_quantities, same_quantity
from app.agent.knowledge import keyterms
from app.config import settings
from training.asr.textgen import CITIES, PRODUCTS

ALIASES = {**{k.lower(): [k.lower(), v] for k, v in PRODUCTS.items()}, **{k.lower(): [k.lower(), v] for k, v in CITIES.items()}}


def has(hyp: str, name: str) -> bool:
    """Script-agnostic: 'Indore' or 'इंदौर' both count; the downstream LLM understands either."""
    h = hyp.lower()
    return any(a.lower() in h for a in ALIASES.get(name.lower(), [name.lower()]))

D = Path("data/asr/test_audio")


def score(hyps, rows):
    refs = [r["label"] for r in rows]
    q = p = c = qn = pn = cn = 0
    for h, r in zip(hyps, rows):
        e = r["entities"]
        if e.get("quantity"):
            qn += 1; q += any(same_quantity(x, e["quantity"]) for x in extract_quantities(h) if x["unit"])
        if e.get("product"):
            pn += 1; p += has(h, e["product"])
        if e.get("city"):
            cn += 1; c += has(h, e["city"])
    return {"wer": round(jiwer.wer(refs, hyps), 4), "cer": round(jiwer.cer(refs, hyps), 4),
            "quantity_acc": round(q / max(1, qn), 4), "product_acc": round(p / max(1, pn), 4),
            "city_acc": round(c / max(1, cn), 4), "n": len(rows)}


CONFIGS = {
    "current_live": dict(smart="true", numerals=None, terms="all"),
    "no_boost": dict(smart="true", numerals=None, terms="none"),
    "no_smart_numerals": dict(smart="false", numerals="true", terms="none"),
    "numerals_safe_terms": dict(smart="false", numerals="true", terms="safe"),
    # language=multi never emits a lone Hindi "हां" in streaming (0/3 live clips); hi got 6/6 short answers
    "hi_numerals_safe_terms": dict(smart="false", numerals="true", terms="safe", lang="hi"),
    "hi_numerals_no_terms": dict(smart="false", numerals="true", terms="none", lang="hi"),
}


def safe_terms() -> list[str]:
    """Keyterms minus generic words that hijack other words ("Pipe" captured "पीस"/piece)."""
    return [k for k in keyterms() if "pipe" not in k.lower()] + ["PVC", "PPR", "piece", "पीस"]


async def main(name: str):
    cfg = CONFIGS[name]
    rows = [json.loads(l) for l in open(D / "manifest.jsonl")]
    params = [("model", "nova-3"), ("language", cfg.get("lang", "multi")), ("smart_format", cfg["smart"]), ("punctuate", "true")]
    if cfg["numerals"]:
        params.append(("numerals", cfg["numerals"]))
    params += [("keyterm", k) for k in {"all": keyterms(), "safe": safe_terms(), "none": []}[cfg["terms"]]]
    sem = asyncio.Semaphore(8)
    async with httpx.AsyncClient(timeout=60) as cl:
        async def one(r):
            async with sem:
                resp = await cl.post("https://api.deepgram.com/v1/listen", params=params,
                                     headers={"Authorization": f"Token {settings.deepgram_api_key}", "Content-Type": "audio/wav"},
                                     content=(D / r["audio"]).read_bytes())
                return resp.json()["results"]["channels"][0]["alternatives"][0]["transcript"]
        hyps = await asyncio.gather(*[one(r) for r in rows])
    s = score(hyps, rows)
    tag = f"deepgram_{name}"
    Path("data/asr").joinpath(f"{tag}_predictions.jsonl").write_text(
        "\n".join(json.dumps({"id": r["id"], "label": r["label"], "hyp": h}, ensure_ascii=False) for r, h in zip(rows, hyps)))
    s["pipe_hallucinations"] = sum("pipe" in h.lower() and "pipe" not in r["label"].lower() for h, r in zip(hyps, rows))
    s["rupee_insertions"] = sum("₹" in h for h in hyps)
    print(f"{tag:32s}", s)
    return s

if __name__ == "__main__":
    for name in (sys.argv[1:] or CONFIGS):
        asyncio.run(main(name))
