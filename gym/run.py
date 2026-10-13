"""Simulation gym: run many agent-vs-simulated-buyer calls, score them against ground truth.

    python -m gym.run --n 20 --noise 0.25 --judge

Agent side = the production code path (same playbook prompt, same per-turn hints, same state
tracker, same message builder). Caller side = an LLM that knows the true requirement. Between
them sits the ASR noise channel. Every agent turn is logged with its exact input messages, so
the good dialogues double as supervised fine-tuning data.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
from pathlib import Path

from app.agent import state as call_state
from app.agent.entities import same_quantity
from app.agent.knowledge import search_catalog
from app.agent.playbooks import make_playbook
from app.analysis import scorecard
from app.config import ROOT, settings
from app.providers.llm_openai import OpenAICompatLLM
from gym.asr_noise import corrupt
from gym.caller import END, caller_messages
from gym.scenarios import Scenario, make_scenarios

TAG_RE = re.compile(r"\[\[([A-Z_]+)\]\]")
MARKDOWN = re.compile(r"[*_#`]+")
CALLER_MODEL = "openai/gpt-oss-20b"
MAX_TURNS = 14


async def agent_reply(llm: OpenAICompatLLM, msgs: list[dict]) -> tuple[str, str]:
    """Same model order as live calls: primary talker, then the fallback model."""
    for model in (settings.llm_model, settings.llm_fallback_model):
        try:
            out = await llm.complete(msgs, model=model, temperature=0.6, max_tokens=220)
            if len(out.strip()) >= 3:
                return out, model
        except Exception:
            continue
    return "", "none"


async def run_one(s: Scenario, llm: OpenAICompatLLM, noise: float, seed: int) -> dict:
    rng = random.Random(seed)
    ctx = {"buyer_name": f"{s.name} ji", "city": s.city, "searched": s.product, "enquiry": s.enquiry}
    pb = make_playbook("buyer_qualification", ctx)
    history = [{"role": "system", "content": pb.system_prompt()}, {"role": "assistant", "content": pb.opening}]
    dialogue = [("agent", pb.opening)]
    turns, tags_seen, asr_errors, low_streak = [], [], [], 0
    t0 = time.time()
    for _ in range(MAX_TURNS):
        said = MARKDOWN.sub("", await llm.complete(caller_messages(s, dialogue), model=CALLER_MODEL,
                                                   temperature=0.8, max_tokens=120)).strip()
        caller_turns = sum(1 for w, _ in dialogue if w == "caller")
        agent_closed = bool(turns) and bool({"END_CALL", "HANDOFF", "WHATSAPP"} & set(TAG_RE.findall(turns[-1]["output"])))
        # premature hang-ups by the simulator would end calls before the agent can do its job
        hung_up = END in said and (caller_turns >= 4 or agent_closed or ("busy_caller" in s.traits and caller_turns >= 2))
        said = said.replace(END, "").strip()
        if not said:
            break
        heard, errs = corrupt(said, rng, noise)
        asr_errors += errs
        conf = 0.6 if errs else 0.92                      # corrupted segments tend to have lower confidence
        low_streak = low_streak + 1 if conf < call_state.LOW_ASR_CONF else 0
        dialogue.append(("caller", said))
        history.append({"role": "user", "content": heard})
        if hung_up:
            break
        hints = call_state.hints_for_turn(pb, heard, conf, low_streak)
        msgs = call_state.build_messages(history, hints)
        raw, model = await agent_reply(llm, msgs)
        tags = TAG_RE.findall(raw)
        spoken = MARKDOWN.sub("", TAG_RE.sub("", raw)).strip()
        tags_seen += tags
        turns.append({"input": msgs, "output": raw.strip(), "model": model, "caller_said": said, "asr_heard": heard,
                      "asr_errors": errs, "slots_before": json.loads(json.dumps(pb.slots))})
        history.append({"role": "assistant", "content": spoken})
        dialogue.append(("agent", spoken))
        await call_state.update(llm, pb, history)
        if {"END_CALL", "HANDOFF"} & set(tags):
            break
    return {"scenario": s.to_dict(), "slots": pb.slots, "tags": tags_seen, "asr_errors": asr_errors,
            "turns": turns, "dialogue": dialogue, "seconds": round(time.time() - t0, 1)}


def evaluate(res: dict) -> dict:
    s, slots = res["scenario"], res["slots"]
    hit = search_catalog(str(slots.get("product") or ""), limit=1)
    product_ok = bool(hit) and hit[0]["name"] == s["product"] and hit[0]["score"] >= 80
    qty_ok = same_quantity(slots.get("quantity") if isinstance(slots.get("quantity"), dict) else None, s["quantity"])
    city_ok = s["city"].lower() in str(slots.get("city") or "").lower()
    handoff = "HANDOFF" in res["tags"]
    agent_turns = [t["output"] for t in res["turns"]]
    words = [len(TAG_RE.sub("", o).split()) for o in agent_turns] or [0]
    q_err = "quantity" in res["asr_errors"]
    return {
        "product_ok": product_ok, "quantity_ok": qty_ok, "city_ok": city_ok,
        "timeline_captured": bool(slots.get("timeline")), "purpose_captured": bool(slots.get("purpose")),
        "full_qualification": product_ok and qty_ok and city_ok and bool(slots.get("timeline")),
        "quantity_confirmed": bool(slots.get("confirmed_quantity")),
        "asr_quantity_error_injected": q_err, "asr_quantity_error_recovered": q_err and qty_ok,
        "handoff_expected": s["expect_handoff"], "handoff_done": handoff,
        "handoff_correct": handoff == s["expect_handoff"],
        "agent_turns": len(agent_turns), "avg_words_per_turn": round(sum(words) / len(words), 1),
        "multi_question_turns": sum(1 for o in agent_turns if o.count("?") > 1),
        "fallback_turns": sum(1 for t in res["turns"] if t["model"] != settings.llm_model),
    }


def summarize(results: list[dict]) -> dict:
    ev = [r["eval"] for r in results]
    n = len(ev)
    rate = lambda k: round(sum(1 for e in ev if e[k]) / n, 3) if n else None
    q_inj = [e for e in ev if e["asr_quantity_error_injected"]]
    by_trait = {}
    for r in results:
        for t in r["scenario"]["traits"]:
            by_trait.setdefault(t, []).append(r["eval"]["full_qualification"])
    judged = [r["judge"]["overall"] for r in results if isinstance(r.get("judge"), dict) and "overall" in r["judge"]]
    return {
        "n": n,
        "full_qualification_rate": rate("full_qualification"),
        "product_accuracy": rate("product_ok"), "quantity_accuracy": rate("quantity_ok"), "city_accuracy": rate("city_ok"),
        "timeline_capture": rate("timeline_captured"), "purpose_capture": rate("purpose_captured"),
        "quantity_confirmation_rate": rate("quantity_confirmed"),
        "asr_quantity_errors_injected": len(q_inj),
        "asr_quantity_error_recovery_rate": round(sum(e["asr_quantity_error_recovered"] for e in q_inj) / len(q_inj), 3) if q_inj else None,
        "handoff_accuracy": rate("handoff_correct"),
        "avg_agent_turns": round(sum(e["agent_turns"] for e in ev) / n, 1) if n else None,
        "avg_words_per_turn": round(sum(e["avg_words_per_turn"] for e in ev) / n, 1) if n else None,
        "multi_question_turn_share": round(sum(e["multi_question_turns"] for e in ev) / max(1, sum(e["agent_turns"] for e in ev)), 3),
        "fallback_turn_share": round(sum(e["fallback_turns"] for e in ev) / max(1, sum(e["agent_turns"] for e in ev)), 3),
        "judge_mean": round(sum(judged) / len(judged), 1) if judged else None,
        "qualification_rate_by_trait": {t: round(sum(v) / len(v), 2) for t, v in sorted(by_trait.items())},
    }


async def main(n: int, noise: float, judge: bool, concurrency: int, seed: int, tag: str):
    out = ROOT / "data" / "gym" / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    llm = OpenAICompatLLM("groq", max_retries=8)
    judge_llm = OpenAICompatLLM("groq", settings.judge_model, max_retries=8)
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []

    async def one(i: int, s: Scenario):
        async with sem:
            try:
                r = await run_one(s, llm, noise, seed + i)
            except Exception as e:
                print(f"  {s.id} FAILED: {e!r}"[:200])
                return
            r["eval"] = evaluate(r)
            if judge:
                rec = {"call_id": s.id, "mode": "buyer_qualification", "context": {}, "slots": r["slots"],
                       "transcript": [{"role": "assistant" if w == "agent" else "user", "text": x, "t_start": k * 5}
                                      for k, (w, x) in enumerate(r["dialogue"])]}
                try:
                    r["judge"] = await scorecard.judge(judge_llm, rec, settings.judge_model)
                except Exception as e:
                    r["judge"] = {"error": str(e)[:200]}
            results.append(r)
            with open(out / "dialogues.jsonl", "a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            e = r["eval"]
            print(f"  {s.id} {s.product:26s} traits={','.join(s.traits):40s} qualified={e['full_qualification']!s:5} "
                  f"qty={e['quantity_ok']!s:5} asr_err={r['asr_errors']} judge={r.get('judge', {}).get('overall', '-')} ({r['seconds']}s)")

    scen = make_scenarios(n, seed)
    await asyncio.gather(*[one(i, s) for i, s in enumerate(scen)])
    summary = summarize(results)
    summary.update({"noise": noise, "talker": settings.llm_model, "caller": CALLER_MODEL, "seed": seed})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("saved to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--noise", type=float, default=0.25)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tag", default="baseline")
    a = ap.parse_args()
    asyncio.run(main(a.n, a.noise, a.judge, a.concurrency, a.seed, a.tag))
