"""Paired A/B on simulated buyers: every scenario runs under arm A, then immediately under arm B, with the same simulated
caller, the same ASR-noise seed and the same API quota. A rate-limit failure drops the PAIR, never one side, so the
comparison stays fair; differences come with a bootstrap 95% interval so noise is not read as an effect.

    python -m gym.compare --a LEAD_TRACKER=off --b LEAD_TRACKER=on --n 20 --seed 101 --tag tracker

Arms are environment settings read when a call's playbook is built (LEAD_TRACKER, AB-style knobs).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time

from app.analysis import scorecard
from app.config import ROOT
from gym.run import Roles, evaluate, run_one
from gym.scenarios import make_scenarios

TAG_RE = re.compile(r"\[\[[A-Z_]+\]\]")
METRICS = {   # name: (per-call value, higher is better)
    "full_qualification": (lambda r: float(r["eval"]["full_qualification"]), True),
    "quantity_ok": (lambda r: float(r["eval"]["quantity_ok"]), True),
    "city_ok": (lambda r: float(r["eval"]["city_ok"]), True),
    "timeline_captured": (lambda r: float(r["eval"]["timeline_captured"]), True),
    "product_ok": (lambda r: float(r["eval"]["product_ok"]), True),
    "reasks": (lambda r: float(r["eval"]["reasks"]), False),
    "second_readbacks": (lambda r: float(r["eval"]["second_readbacks"]), False),
    "unit_q_single_unit": (lambda r: float(r["eval"]["unit_questions_single_unit"]), False),
    "multi_question_turns": (lambda r: r["eval"]["multi_question_turns"] / max(1, r["eval"]["agent_turns"]), False),
    "empty_replies": (lambda r: float(sum(1 for t in r["turns"] if not TAG_RE.sub("", t["output"]).strip())), False),
    "agent_turns": (lambda r: float(r["eval"]["agent_turns"]), None),
    "judge": (lambda r: r["judge"].get("overall") if isinstance(r.get("judge"), dict) else None, True),
}


def _env(spec: str) -> dict:
    return dict(kv.split("=", 1) for kv in spec.split(",") if kv)


def bootstrap(diffs: list[float], iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters)]


def paired_summary(pairs: list[tuple[dict, dict]]) -> dict:
    out = {}
    for name, (fn, higher) in METRICS.items():
        xs = [(fn(a), fn(b)) for a, b in pairs]
        xs = [(x, y) for x, y in xs if x is not None and y is not None]
        if not xs:
            continue
        d = [y - x for x, y in xs]
        lo, hi = bootstrap(d) if len(d) >= 5 else (None, None)
        verdict = "n/a"
        if lo is not None and higher is not None:
            better = lo > 0 if higher else hi < 0
            worse = hi < 0 if higher else lo > 0
            verdict = "B better" if better else "B worse" if worse else "no clear difference"
        out[name] = {"n": len(xs), "A": round(sum(x for x, _ in xs) / len(xs), 3), "B": round(sum(y for _, y in xs) / len(xs), 3),
                     "diff": round(sum(d) / len(d), 3), "ci95": [round(lo, 3), round(hi, 3)] if lo is not None else None,
                     "verdict": verdict}
    return out


async def run_arm(env: dict, s, R: Roles, noise: float, seed: int, judge: bool) -> dict:
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        r = await asyncio.wait_for(run_one(s, R, noise, seed), 300)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    r["eval"] = evaluate(r, R.talker.members[0].name)
    if judge:
        rec = {"call_id": s.id, "mode": "buyer_qualification", "context": {}, "slots": r["slots"],
               "transcript": [{"role": "assistant" if w == "agent" else "user", "text": x, "t_start": k * 5}
                              for k, (w, x) in enumerate(r["dialogue"])]}
        try:
            r["judge"] = await asyncio.wait_for(scorecard.judge(R.judge, rec), 180)
        except Exception as e:
            r["judge"] = {"error": str(e)[:200]}
    return r


async def main(a: str, b: str, n: int, seed: int, noise: float, judge: bool, tag: str, talker: str | None = None,
               caller: str | None = None):
    out = ROOT / "data" / "gym" / f"{time.strftime('%Y%m%d-%H%M%S')}-ab-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    # a single talker model (no cross-model fallback): otherwise rate limits hit the arms at different moments and
    # each arm ends up on a different model mix, which confounds the comparison (2026-12-06: A 68% qwen, B 33%)
    R, ea, eb = Roles(talker, caller), _env(a), _env(b)
    pairs, dropped = [], 0
    for i, s in enumerate(make_scenarios(n, seed)):
        try:
            ra = await run_arm(ea, s, R, noise, seed + i, judge)
            rb = await run_arm(eb, s, R, noise, seed + i, judge)
        except Exception as e:
            dropped += 1
            print(f"  {s.id} pair dropped: {e!r}"[:200], flush=True)
            continue
        pairs.append((ra, rb))
        with open(out / "pairs.jsonl", "a") as f:
            f.write(json.dumps({"scenario": s.id, "A": ra, "B": rb}, ensure_ascii=False) + "\n")
        print(f"  {s.id} {s.product:24s} A qual={ra['eval']['full_qualification']!s:5} qty={ra['eval']['quantity_ok']!s:5} | "
              f"B qual={rb['eval']['full_qualification']!s:5} qty={rb['eval']['quantity_ok']!s:5}", flush=True)
    summary = {"A": a, "B": b, "pairs": len(pairs), "dropped": dropped, "seed": seed, "noise": noise,
               "talker": R.talker.name, "caller": R.caller.name, "metrics": paired_summary(pairs)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("saved to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="arm A env, e.g. LEAD_TRACKER=off")
    ap.add_argument("--b", required=True, help="arm B env, e.g. LEAD_TRACKER=on")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--noise", type=float, default=0.25)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--tag", default="ab")
    ap.add_argument("--talker", default=None, help="pin ONE talker model, e.g. groq:qwen/qwen3.8-27b")
    ap.add_argument("--caller", default=None)
    x = ap.parse_args()
    asyncio.run(main(x.a, x.b, x.n, x.seed, x.noise, x.judge, x.tag, x.talker, x.caller))
    sys.stdout.flush()
    os._exit(0)
