"""Turn SFT-model samples into DPO preference pairs (on-policy: the student learns from its OWN mistakes).

For each prompt the SFT student produced K samples on Kaggle. Each sample gets
  1) deterministic rule violations (training/rules.py) - hard constraints
  2) a comparative rank from the judge LLM (all K shown together; ranking is more reliable than scores)
chosen   = best sample with zero violations (or the teacher reference if no sample is clean)
rejected = a sample with violations, else the judge's last-ranked sample if it is clearly worse

    python -m training.build_dpo data/kaggle/asha-sft/dpo_candidates.jsonl --out data/train
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

from app.agent.state import HINT_PREFIX
from app.providers.llm_openai import chain
from app.config import settings
from training.rules import check_turn

RANK_PROMPT = """You are auditing replies of an IndiaMART phone agent (Hinglish voice call). Given the conversation
(the last user message includes a PRIVATE hint the agent must follow but never read aloud) and {k} candidate
replies, rank them best to worst. Criteria: follows the hint (read-back / conflict / unit / confusable checks),
asks at most one clear question, short and natural spoken Hinglish, no invented facts, moves the call forward.
Return JSON: {{"ranking": [indices best->worst], "reason": "one line"}}"""


def hints_of(prompt: list[dict]) -> str:
    last = prompt[-1]["content"]
    return last.split("[CALLER]:")[0] if last.startswith(HINT_PREFIX) else ""


async def rank(judge, prompt, outs) -> list[int] | None:
    """Comparative ranking by the judge. Returns None if the judge failed: a failed ranking must never be
    treated as a real preference (that would create random chosen/rejected pairs)."""
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in prompt[1:][-8:])
    cands = "\n".join(f"[{i}] {o}" for i, o in enumerate(outs))
    msgs = [{"role": "system", "content": RANK_PROMPT.format(k=len(outs))},
            {"role": "user", "content": f"CONVERSATION:\n{convo}\n\nCANDIDATES:\n{cands}"}]
    try:
        r = await judge.complete_json(msgs, max_tokens=2000, reasoning="low")
        order = [int(i) for i in r.get("ranking", []) if str(i).lstrip("-").isdigit() and 0 <= int(i) < len(outs)]
        if len(set(order)) < 2:
            return None
        return order + [i for i in range(len(outs)) if i not in order]
    except Exception:
        return None


async def main(src: Path, out: Path, concurrency: int):
    rows = [json.loads(l) for l in open(src)]
    judge = chain(settings.judge_llm, max_retries=4)
    cache_path = out / "dpo_rank_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    sem = asyncio.Semaphore(concurrency)
    pairs, why = [], Counter()

    async def one(r):
        prompt, outs = r["prompt"], [o for o in r["outputs"] if o.strip()]
        if len(outs) < 2:
            return
        h = hints_of(prompt)
        viol = [check_turn(o, h, turn_index=1) for o in outs]
        key = hashlib.sha1(json.dumps([prompt[-1]["content"], outs], ensure_ascii=False).encode()).hexdigest()
        order = cache.get(key)
        if order is None:
            async with sem:
                order = await rank(judge, prompt, outs)
            if order is not None:
                cache[key] = order
        if order is None:
            why["judge_failed_skipped"] += 1
            order = list(range(len(outs)))
            if not any(viol):           # without a ranking only rule violations can define a preference
                return
        clean = [i for i in order if not viol[i]]
        dirty = [i for i in order if viol[i]]
        if clean:
            chosen = outs[clean[0]]
        elif r.get("reference") and not check_turn(r["reference"], h):
            chosen = r["reference"]
        else:
            return
        if dirty:
            rej = dirty[-1]
            why.update(viol[rej])
        elif len(clean) >= 2 and key in cache and order.index(clean[-1]) >= len(outs) - 1:
            rej = clean[-1]
            why["judge_ranked_last"] += 1
        else:
            return
        if outs[rej].strip() == chosen.strip():
            return
        pairs.append({"prompt": prompt, "chosen": chosen, "rejected": outs[rej]})

    out.mkdir(parents=True, exist_ok=True)
    await asyncio.gather(*[one(r) for r in rows])
    cache_path.write_text(json.dumps(cache))
    with open(out / "dpo_pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    stats = {"prompts": len(rows), "pairs": len(pairs), "rejected_because": dict(why)}
    (out / "dpo_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def rules_only(src: Path, out: Path, merge: list[Path]):
    """Judge-free pairs: rejected = sample breaking the most rules, chosen = clean sample closest to the
    verified teacher reply. Costs no API calls, so it scales with GPU sampling alone."""
    from rapidfuzz import fuzz
    rows = [json.loads(l) for l in open(src)]
    pairs, why = [], Counter()
    for r in rows:
        prompt, outs = r["prompt"], [o for o in r["outputs"] if o.strip()]
        h = hints_of(prompt)
        prev = next((m["content"] for m in reversed(prompt) if m["role"] == "assistant"), "")
        viol = [check_turn(o, h, turn_index=1, prev_reply=prev) for o in outs]
        clean = [o for o, v in zip(outs, viol) if not v]
        dirty = sorted([(len(v), o, v) for o, v in zip(outs, viol) if v], key=lambda x: -x[0])
        if not clean and r.get("reference") and not check_turn(r["reference"], h, prev_reply=prev):
            clean = [r["reference"]]
        if not clean or not dirty:
            continue
        ref = r.get("reference") or ""
        chosen = max(clean, key=lambda o: fuzz.ratio(o, ref))
        _, rejected, v = dirty[0]
        why.update(v)
        pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": "rules"})
    seen = {json.dumps(p["prompt"][-1]["content"]) + p["rejected"] for p in pairs}
    for m in merge:                         # keep earlier verified pairs (judge-ranked), de-duplicated
        for l in open(m):
            p = json.loads(l)
            if json.dumps(p["prompt"][-1]["content"]) + p["rejected"] not in seen:
                pairs.append({**p, "source": p.get("source", "judge+rules v1")})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "dpo_pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    stats = {"prompts": len(rows), "pairs": len(pairs), "rule_pairs": sum(p["source"] == "rules" for p in pairs),
             "rejected_because": dict(why)}
    (out / "dpo_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/train"))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--rules-only", action="store_true", help="judge-free pairs from rule violations")
    ap.add_argument("--merge", type=Path, nargs="*", default=[], help="existing pair files to merge in")
    a = ap.parse_args()
    if a.rules_only:
        rules_only(a.src, a.out, a.merge)
    else:
        asyncio.run(main(a.src, a.out, a.concurrency))
