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
import os

os.environ.setdefault("HEALTH_ALERTS", "0")      # simulated calls must not raise operational alerts
import sys
import json
import random
import re
import time

from app.agent import state as call_state
from app.agent.entities import same_quantity
from app.agent.knowledge import search_catalog
from app.agent.playbooks import normalize_tags, make_playbook
from app.analysis import scorecard
from app.config import ROOT, settings
from app.providers.llm_openai import ChainLLM, chain
from gym.asr_noise import corrupt
from gym.caller import END, caller_messages
from gym.scenarios import Scenario, make_scenarios

TAG_RE = re.compile(r"\[\[([A-Z_]+)\]\]")
MARKDOWN = re.compile(r"[*_#`]+")
MAX_TURNS = 14


class Roles:
    """Same role chains as live calls (settings.talker etc.), with more retries for batch work."""
    def __init__(self, talker: str | None = None, caller: str | None = None, state: str | None = None):
        self.talker = chain(talker or (settings.talker if settings.allow_paid_batch else settings.gym_talker_llm), max_retries=6)
        self.state = chain(state or settings.gym_state_llm, max_retries=6)
        self.judge = chain(settings.gym_judge_llm, max_retries=2)
        self.caller = chain(caller or settings.gym_caller_llm, max_retries=6)


async def agent_reply(talker: ChainLLM, msgs: list[dict]) -> tuple[str, str]:
    """Streams through the same fallback chain as a live call (incl. truncation protection)."""
    out = "".join([t async for t in talker.stream(msgs, temperature=0.6, max_tokens=220)])
    return out, talker.last_used or "none"


async def run_one(s: Scenario, R: Roles, noise: float, seed: int) -> dict:
    rng = random.Random(seed)
    ctx = {"buyer_name": f"{s.name} ji", "city": s.city, "searched": s.product, "enquiry": s.enquiry}
    pb = make_playbook("buyer_qualification", ctx)
    history = [{"role": "system", "content": pb.system_prompt()}, {"role": "assistant", "content": pb.opening}]
    dialogue = [("agent", pb.opening)]
    turns, tags_seen, asr_errors, low_streak = [], [], [], 0
    t0 = time.time()
    for _ in range(MAX_TURNS):
        said = MARKDOWN.sub("", await R.caller.complete(caller_messages(s, dialogue), temperature=0.8,
                                                        max_tokens=120, reasoning=None, timeout=120)).strip()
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
        last_agent = next((x["content"] for x in reversed(history) if x["role"] == "assistant"), "")
        hints = call_state.hints_for_turn(pb, heard, conf, low_streak, last_agent)
        call_state.commit_turn(pb, heard, last_agent)
        student = R.talker.members[0].provider in ("mlx", "ollama", "vllm")   # local students: trained format
        msgs = call_state.build_messages(history, hints, student=student)
        raw, model = await agent_reply(R.talker, msgs)
        raw = normalize_tags(raw)
        tags = TAG_RE.findall(raw)
        spoken = MARKDOWN.sub("", TAG_RE.sub("", raw)).strip()
        tags_seen += tags
        turns.append({"input": msgs, "output": raw.strip(), "model": model, "caller_said": said, "asr_heard": heard,
                      "asr_errors": errs, "slots_before": json.loads(json.dumps(pb.slots))})
        history.append({"role": "assistant", "content": spoken})
        dialogue.append(("agent", spoken))
        await call_state.update(R.state, pb, history)
        if {"END_CALL", "HANDOFF"} & set(tags):
            break
    return {"scenario": s.to_dict(), "slots": pb.slots, "tags": tags_seen, "asr_errors": asr_errors,
            "turns": turns, "dialogue": dialogue, "seconds": round(time.time() - t0, 1)}


def bookkeeping_errors(res: dict) -> dict:
    """Independent of whichever agent ran: replay the dialogue through the lead tracker as an observer and count agent
    questions about fields that were already settled (re-asks), second read-backs of a quantity, and unit questions
    for single-unit products."""
    from app.agent import tracker as T
    ctx = {"city": res["scenario"]["city"], "searched": res["scenario"]["product"]}
    st, last, reask, rb2, unit_q = T.new_state(ctx), "", 0, 0, 0
    single = len(T.units_for(res["scenario"]["product"])) == 1
    for who, text in res["dialogue"]:
        if who == "caller":
            st = T.observe(st, text, last, ctx)
            continue
        tp, done = T.topics(text), set(T.settled(st))
        if (("quantity" in tp and "quantity" in done) or ("city" in tp and "city" in done)
                or ("timeline" in tp and "timeline" in done)):
            reask += 1
        if "readback" in tp and st["quantity"]["readbacks"] >= 1:
            rb2 += 1
        if "unit" in tp and single:
            unit_q += 1
        last = text
    return {"reasks": reask, "second_readbacks": rb2, "unit_questions_single_unit": unit_q}


def evaluate(res: dict, primary: str = "") -> dict:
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
        "fallback_turns": sum(1 for t in res["turns"] if primary and t["model"] != primary),
        **bookkeeping_errors(res),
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
        "reasks_per_call": round(sum(e["reasks"] for e in ev) / n, 2) if n else None,
        "second_readbacks_per_call": round(sum(e["second_readbacks"] for e in ev) / n, 2) if n else None,
        "unit_questions_single_unit": sum(e["unit_questions_single_unit"] for e in ev),
        "range_or_quantity_ok_share": rate("quantity_ok"),
        "qualification_rate_by_trait": {t: round(sum(v) / len(v), 2) for t, v in sorted(by_trait.items())},
    }


async def main(n: int, noise: float, judge: bool, concurrency: int, seed: int, tag: str, talker: str | None = None,
               caller: str | None = None, state: str | None = None):
    out = ROOT / "data" / "gym" / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    R = Roles(talker, caller, state)
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []

    async def one(i: int, s: Scenario):
        async with sem:
            try:
                r = await asyncio.wait_for(run_one(s, R, noise, seed + i), 300)   # never let one call block a batch
            except Exception as e:
                print(f"  {s.id} FAILED: {e!r}"[:200])
                return
            r["eval"] = evaluate(r, R.talker.members[0].name)
            if judge:
                rec = {"call_id": s.id, "mode": "buyer_qualification", "context": {}, "slots": r["slots"],
                       "transcript": [{"role": "assistant" if w == "agent" else "user", "text": x, "t_start": k * 5}
                                      for k, (w, x) in enumerate(r["dialogue"])]}
                try:
                    r["judge"] = await asyncio.wait_for(scorecard.judge(R.judge, rec), 180)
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
    summary.update({"noise": noise, "talker": R.talker.name, "caller": R.caller.name, "state": R.state.name,
                    "judge": R.judge.name, "seed": seed})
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
    ap.add_argument("--talker", default=None, help="override talker chain, e.g. mlx:mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--caller", default=None, help="override simulated-caller chain")
    ap.add_argument("--state", default=None, help="override state-tracker chain")
    a = ap.parse_args()
    asyncio.run(main(a.n, a.noise, a.judge, a.concurrency, a.seed, a.tag, a.talker, a.caller, a.state))
    # the run is saved; leftover HTTP client threads kept the process alive for 10+ min after finishing (2026-12-05)
    sys.stdout.flush()
    os._exit(0)
