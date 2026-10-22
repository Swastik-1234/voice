"""Regression harness: run every case through the production call engine with a chosen brain, check it, report.

    python -m harness.run --talker mlx:asha-student --label ours          # our fine-tuned model (local, free)
    python -m harness.run --talker groq:qwen/qwen3.8-27b --label groq
    python -m harness.run --talker sarvam:sarvam-105b-conversations --label sarvam   # spends Sarvam credit
    python -m harness.run --label ours --baseline data/eval/<earlier>.json          # flags regressions
Options: --only <id substring>, --category <name>, --state <llm spec|none> (slot tracker; slot checks need it).
Results: data/eval/<timestamp>-<label>.json (+ printed table). The mic and the voice are fakes; everything else
(guards, repeat check, hints, tags, emotion, persona rules) is the real code path.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from app.agent.playbooks import make_playbook  # noqa: E402
from app.config import settings  # noqa: E402
from app.pipeline.session import CallSession  # noqa: E402
from app.providers.base import TranscriptEvent  # noqa: E402
from app.providers.llm_openai import chain  # noqa: E402
from harness.cases import CASES  # noqa: E402
from harness.checks import specific, universal  # noqa: E402
from tests.fakes import FakeSTT, FakeTTS  # noqa: E402

OUT = Path("data/eval")


class SarvamTTS(FakeTTS):
    """Fake voice that the session treats as Bulbul (production): Devanagari + digits, whole-sentence pushes."""


async def run_case(case: dict, talker: str, state: str) -> dict:
    events, replies_by_turn, tags = [], [], []
    current: list[str] = []

    async def send_json(d):
        t = d.get("type")
        if t == "agent_text" and d.get("text"):
            if d.get("replace") and current:
                current[-1] = d["text"]
            else:
                current.append(d["text"])
        elif t == "event":
            events.append({"kind": d.get("kind"), "detail": d.get("detail")})

    async def send_audio(b): ...
    tts = SarvamTTS()
    tts.pace = settings.sarvam_tts_pace
    llm = chain(talker, max_retries=3)
    state_llm = None if state == "none" else chain(state, max_retries=3)
    s = CallSession(make_playbook(case["mode"], case["scenario"]), lambda cb, keyterms=None: FakeSTT(cb), tts, llm,
                    send_json, send_audio, state_llm=state_llm)
    await s.start()
    if s.reply_task:
        await asyncio.wait_for(s.reply_task, 120)
    opening = " ".join(current)
    ttft = []
    held, cut_ins = [], []
    for i, turn in enumerate(case["turns"]):
        # a turn is "text", or {"say": fragment, "pause": seconds of silence, "then": the rest of the thought}
        text, pause, rest = (turn, 0.0, None) if isinstance(turn, str) else (turn["say"], turn.get("pause", 0.0), turn.get("then"))
        current.clear()
        while s.state != "listening" and not s.ended:
            await s._tick()
            await asyncio.sleep(0.02)
            if s.reply_task and s.reply_task.done() and s.now() >= s.play_end:
                await s._on_reply_played()
        if s.ended:
            break
        n_hold = len([e for e in events if e["kind"] == "hold_floor"])
        before = s.reply_task                              # the previous reply's (finished) task
        new_reply = lambda: s.reply_task is not None and s.reply_task is not before
        await s._on_transcript(TranscriptEvent(text=text, is_final=True, confidence=0.95))
        if rest is not None:
            # the caller pauses mid-thought: step through the silence; the agent must NOT answer the fragment
            for t in [x / 10 for x in range(5, int(pause * 10) + 1, 5)]:
                s.last_voice = s.last_text_change = s.now() - t
                await s._tick()
                if new_reply():
                    cut_ins.append(f"turn {i}: answered the half thought after {t:.1f} s of pause")
                    break
            await s._on_transcript(TranscriptEvent(text=rest, is_final=True, confidence=0.95))
        for t in (2.0, 3.0, 5.6, 12.6):                 # silence after the caller stops: done / hold / hold max
            s.last_voice = s.last_text_change = s.now() - t
            await s._tick()
            if new_reply():
                break
        if new_reply():
            await asyncio.wait_for(s.reply_task, 120)
        if len([e for e in events if e["kind"] == "hold_floor"]) > n_hold:
            held.append(i)
        if s._state_tasks:
            await asyncio.gather(*list(s._state_tasks), return_exceptions=True)
        replies_by_turn.append(" ".join(current).strip())
        if s.metrics and s.metrics[-1].llm_ttft_ms:
            ttft.append(s.metrics[-1].llm_ttft_ms)
        tags += list(s.pending_tags or [])
    await s.stop()
    run = {"id": case["id"], "category": case["category"], "mode": case["mode"], "opening": opening,
           "user_turns": [t if isinstance(t, str) else t["say"] + " … " + (t.get("then") or "") for t in case["turns"]],
           "replies": replies_by_turn, "slots": dict(s.pb.slots), "tags": tags,
           "events": [e["kind"] for e in events], "emotions": [str(e["detail"]).split(" ")[0] for e in events
                                                               if e["kind"] == "caller_emotion"],
           "llm_ttft_ms": ttft, "answered_by": getattr(llm, "last_used", None), "held_turns": held,
           "cut_ins": cut_ins, "user_said": [h["content"] for h in s.history if h["role"] == "user"]}
    run["failures"] = universal(run) + specific(run, case.get("expect") or {}) + cut_ins
    if held and not (case.get("expect") or {}).get("hold"):
        run["failures"].append(f"waited without a reason (held the floor) on turn(s) {held}")
    run["passed"] = not run["failures"]
    return run


async def main(a):
    cases = [c for c in CASES if (not a.only or a.only in c["id"]) and (not a.category or c["category"] == a.category)]
    results = []
    for c in cases:
        for k in range(a.reps):
            t = time.time()
            try:
                r = await run_case(c, a.talker, a.state)
            except Exception as e:                      # a crash is a failed case, never a crashed harness
                r = {"id": c["id"], "category": c["category"], "passed": False, "failures": [f"crashed: {e!r}"[:200]],
                     "replies": [], "llm_ttft_ms": []}
            r["rep"] = k
            results.append(r)
            mark = "PASS" if r["passed"] else "FAIL"
            print(f"{mark}  {c['id']:32s} {time.time() - t:5.1f}s  {'; '.join(r['failures'])[:150]}", flush=True)
    by = defaultdict(lambda: [0, 0])
    for r in results:
        by[r["category"]][0] += r["passed"]
        by[r["category"]][1] += 1
    tt = sorted(x for r in results for x in r.get("llm_ttft_ms", []))
    print(f"\n{a.label}: {sum(r['passed'] for r in results)}/{len(results)} runs passed ({len(cases)} cases x {a.reps})")
    if a.reps > 1:
        per = defaultdict(list)
        for r in results:
            per[r["id"]].append(r["passed"])
        flaky = {k: f"{sum(v)}/{len(v)}" for k, v in per.items() if 0 < sum(v) < len(v)}
        always = [k for k, v in per.items() if not any(v)]
        print(f"   flaky (sometimes fail): {flaky}\n   always fail: {always}")
    for k, (p, n) in sorted(by.items()):
        print(f"   {k:14s} {p}/{n}")
    if tt:
        print(f"   LLM first text p50 {tt[len(tt) // 2]} ms, p90 {tt[int(len(tt) * 0.9)]} ms")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{time.strftime('%Y%m%d-%H%M%S')}-{a.label}.json"
    path.write_text(json.dumps({"label": a.label, "talker": a.talker, "results": results}, ensure_ascii=False, indent=1))
    print("saved", path)
    if a.baseline:
        base = {r["id"]: r["passed"] for r in json.load(open(a.baseline))["results"]}   # (last rep per case)
        worse = [r["id"] for r in results if base.get(r["id"]) and not r["passed"]]
        better = [r["id"] for r in results if base.get(r["id"]) is False and r["passed"]]
        print(f"vs baseline: {len(better)} fixed {better} | {len(worse)} REGRESSED {worse}")
        if worse:
            sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--talker", default="mlx:asha-student")
    ap.add_argument("--state", default="groq:openai/gpt-oss-20b,groq:qwen/qwen3.8-27b")
    ap.add_argument("--label", default="run")
    ap.add_argument("--only")
    ap.add_argument("--category")
    ap.add_argument("--baseline")
    ap.add_argument("--reps", type=int, default=1, help="runs per case: sampling models need a pass RATE")
    asyncio.run(main(ap.parse_args()))
