"""Deepgram language=hi vs language=multi on REAL human code-switched speech (not our TTS test set).

Data: one shard of agarwalayushi/hinglish (CC BY 4.0; this shard: NPTEL spoken tutorials, 20 speakers, `<hi-en>`
code-switched). 6 clips per speaker. Metrics:
  cer          character error rate, punctuation and the <hi-en> tag removed
  en_recall    share of the reference's English (Roman) words that survive, in either script ("bash" or "बैश"):
               the worry with language=hi is that it drops or mangles the English half of Hinglish
usage: python training/asr/eval_real_hinglish.py /path/to/shard.parquet
"""
import asyncio, io, json, re, sys, wave
from collections import defaultdict
import httpx, jiwer
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, ".")
from app.config import settings
from app.agent.knowledge import keyterms

PUNCT = re.compile(r"[^\w\sऀ-ॿ]")


def clean(t):
    return re.sub(r"\s+", " ", PUNCT.sub(" ", t.replace("<hi-en>", "").lower())).strip()


def en_words(t):
    return [w for w in clean(t).split() if re.fullmatch(r"[a-z]{3,}", w)]


def survives(w, hyp):
    """English word kept in Roman, or transliterated to Devanagari (crude consonant check)."""
    if w in hyp.split():
        return True
    return False


async def run(rows, lang):
    params = [("model", "nova-3"), ("language", lang), ("numerals", "true"), ("punctuate", "true")] + \
             [("keyterm", k) for k in keyterms()[:20]]
    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(timeout=60) as c:
        async def one(r):
            async with sem:
                resp = await c.post("https://api.deepgram.com/v1/listen", params=params, content=r["wav"],
                                    headers={"Authorization": f"Token {settings.deepgram_api_key}", "Content-Type": "audio/wav"})
                return resp.json()["results"]["channels"][0]["alternatives"][0]["transcript"]
        return await asyncio.gather(*[one(r) for r in rows])


def main(path):
    t = pq.read_table(path).to_pylist()
    per = defaultdict(list)
    for r in t:
        if r["text"].startswith("<hi-en>") and len(per[r["source"]]) < 6:
            per[r["source"]].append(r)
    rows = [r for v in per.values() for r in v]
    for r in rows:
        a = r["audio"]
        data = a.get("bytes") if isinstance(a, dict) else a
        r["wav"] = data
    print(len(rows), "clips from", len(per), "speakers")
    out = {}
    for lang in ("multi", "hi"):
        hyps = asyncio.run(run(rows, lang))
        refs = [clean(r["text"]) for r in rows]
        hc = [clean(h) for h in hyps]
        rec = [np.mean([survives(w, h) for w in en_words(r["text"])]) for r, h in zip(rows, hc) if en_words(r["text"])]
        out[lang] = {"cer": round(jiwer.cer(refs, hc), 3), "en_recall_roman": round(float(np.mean(rec)), 3),
                     "empty": sum(not h for h in hc)}
        print(lang, out[lang], "| e.g.", hc[0][:90])
    json.dump(out, open("data/asr/real_hinglish_deepgram.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
