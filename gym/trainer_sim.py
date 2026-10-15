"""Validate the role-play trainer with simulated trainees.

An LLM plays the TRAINEE at two skill levels against every supplier persona:
  strong = permission, discovery first, short accurate pitch tied to the need, handles objections, asks for a
           meeting at a specific time
  weak   = typical new-executive mistakes: pitches immediately in long monologues, jargon, argues, pushes after a
           no, vague close
The persona and the evaluator are the production ones (same prompts, same hint/state path as a live call).
A useful trainer must (1) let strong trainees book meetings, (2) resist weak ones, and (3) score them far apart.

usage: python -m gym.trainer_sim [--personas all] [--levels strong,weak] [--max-turns 9]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

from app.agent import state as call_state
from app.agent.knowledge import plan_text
from app.agent.playbooks import TRAINER_PERSONAS, call_ending_tags, make_playbook, normalize_tags, use_script
from app.analysis import scorecard
from app.config import settings
from app.providers import make_judge_llm
from app.providers.llm_openai import chain

TAG = re.compile(r"\[\[([A-Z_]+)\]\]")
TRAINEE = {
    "strong": """You are Rahul, an IndiaMART sales executive cold-calling a supplier. You are GOOD at this.
Goal: get the supplier interested in the basic monthly plan and agree to a short meeting.
Do: introduce yourself and ask if it is a good time; ask about their business, current enquiries and past experience
BEFORE pitching; keep every turn under 30 words; link the plan to what they told you; on objections acknowledge, ask why,
then answer; state facts accurately; never promise guaranteed orders; ask for a meeting at a SPECIFIC day and time.""",
    "expert": """You are Rahul, a TOP IndiaMART sales executive. You read the supplier's reaction and adapt:
- Busy/dismissive: ask for 30 seconds, one sharp question about their enquiries, then ask for a 15-minute meeting at a
  specific time that suits THEM ("aapke liye kab theek rahega, shaam 6 ya kal subah 10?").
- Angry or burned before: apologise sincerely for the bad experience, ask what exactly went wrong, do not defend
  IndiaMART; explain how lead filters (quantity, region) fix that problem; offer a no-commitment meeting to set them up.
- Price-sensitive: give the price straight, then frame it against one order's value or cost per BuyLead; never
  discount; offer to show sample BuyLeads from their category in the meeting.
- Confused: simple Hindi, no jargon, one idea per turn, check understanding ("samajh aaya?"), clarify there is no
  commission and they can stop after 3 months; invite whoever helps them (family/staff) to the meeting.
- Curious: answer precisely, admit what you don't know ("exact number meeting mein dikhaunga"), fix a specific time.
Always: under 30 words per turn, discovery before pitch, accurate facts, no guarantees, confirm day and time.""",
    "weak": """You are Rahul, a NEW IndiaMART sales executive on your first week, cold-calling a supplier. Make the typical
beginner mistakes, naturally (do not exaggerate into a caricature):
- start pitching the plan in your first or second turn, in long turns of 50-70 words full of features and jargon
  (BuyLeads, TrustSEAL, visibility, ROI) without explaining them;
- don't ask about their business; if they object, argue that IndiaMART is the best and repeat the pitch;
- when asked the price, dodge it or immediately offer a discount;
- close vaguely ("toh sir, aap ready ho na? milte hain kabhi").""",
}


def _trainee_msgs(level: str, history: list[dict]) -> list[dict]:
    sys = (TRAINEE[level] + f"\n\nPLAN FACTS: {plan_text()}\n\nSpeak Hinglish in Roman script. Output only what you say. "
           "If the supplier has clearly ended the call, reply exactly [[BYE]].")
    # from the trainee's point of view the supplier is the "user"
    flip = [{"role": "user" if m["role"] == "assistant" else "assistant", "content": m["content"]}
            for m in history if m["role"] in ("user", "assistant")]
    return [{"role": "system", "content": sys}] + flip


async def run_one(persona: dict, level: str, talker, trainee_llm, state_llm, judge_llm, max_turns: int) -> dict:
    pb = use_script(make_playbook("trainer", persona["id"]), "devanagari_digits")
    history = [{"role": "system", "content": pb.system_prompt()}, {"role": "assistant", "content": pb.opening}]
    transcript, user_segs, agent_segs, t = [], [], [], 0.0

    def stamp(role, text):
        nonlocal t
        dur = max(0.8, len(text.split()) / 2.5)                 # ~150 wpm
        transcript.append({"role": role, "text": text, "t_start": round(t, 2), "t_end": round(t + dur, 2)})
        (user_segs if role == "user" else agent_segs).append([t, t + dur])
        t += dur + 0.8
    stamp("assistant", pb.opening)
    outcome, tags = "ongoing", []
    for _ in range(max_turns):
        said = (await trainee_llm.complete(_trainee_msgs(level, history), temperature=0.7, max_tokens=200)).strip()
        if not said or "[[BYE]]" in said:
            break
        history.append({"role": "user", "content": said})
        stamp("user", said)
        await call_state.update(state_llm, pb, history)
        hints = call_state.hints_for_turn(pb, said, 1.0, 0)
        reply = "".join([x async for x in talker.stream(call_state.build_messages(history, hints), temperature=0.6,
                                                         max_tokens=220)])
        reply = normalize_tags(reply)
        spoken = TAG.sub("", reply).strip()
        tags = call_ending_tags(spoken, TAG.findall(reply))
        history.append({"role": "assistant", "content": spoken or reply})
        stamp("assistant", spoken)
        if tags:
            outcome = {"MEETING_BOOKED": "meeting_booked", "FOLLOW_UP": "follow_up"}.get(tags[0], "hung_up")
            break
    pb.slots["outcome"] = outcome
    rec = {"call_id": f"sim-{persona['id']}-{level}", "mode": "trainer", "context": pb.context, "slots": pb.slots,
           "transcript": transcript, "user_segments": user_segs, "agent_segments": agent_segs, "events": [], "metrics": []}
    card = await scorecard.build(judge_llm, rec)
    j = card.get("judge", {})
    return {"persona": persona["id"], "level": level, "outcome": outcome, "overall": j.get("overall"),
            "scores": {k: (v.get("score") if isinstance(v, dict) else v) for k, v in (j.get("scores") or {}).items()},
            "trainee_turns": sum(1 for x in transcript if x["role"] == "user"),
            "final_mood": {k: pb.slots.get(k) for k in ("interest", "patience")},
            "summary": j.get("summary") or j.get("error"), "improvements": j.get("improvements"),
            "transcript": transcript}


async def main(a):
    personas = [p for p in TRAINER_PERSONAS if a.personas == "all" or p["id"] in a.personas.split(",")]
    talker = chain(settings.talker if settings.allow_paid_batch else settings.gym_talker_llm, max_retries=6)
    trainee_llm = chain(a.trainee, max_retries=6)
    state_llm = chain(a.state, max_retries=6)
    judge_llm = make_judge_llm() if settings.allow_paid_batch else chain(settings.gym_judge_llm, max_retries=2)
    sem = asyncio.Semaphore(a.concurrency)

    async def guarded(p, lv):
        async with sem:
            try:
                return await run_one(p, lv, talker, trainee_llm, state_llm, judge_llm, a.max_turns)
            except Exception as e:
                return {"persona": p["id"], "level": lv, "error": str(e)[:200]}
    results = await asyncio.gather(*[guarded(p, lv) for p in personas for lv in a.levels.split(",") for _ in range(a.reps)])
    out = Path("data/gym") / f"{time.strftime('%Y%m%d-%H%M%S')}-trainer-sim"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results))
    ok = [r for r in results if "error" not in r]
    print(f"\n{'persona':18} {'level':7} {'outcome':15} {'score':>5}  turns  mood(int/pat)")
    for r in results:
        if "error" in r:
            print(f"{r['persona']:18} {r['level']:7} ERROR {r['error'][:80]}")
            continue
        print(f"{r['persona']:18} {r['level']:7} {r['outcome']:15} {r['overall'] if r['overall'] is not None else '-':>5}  "
              f"{r['trainee_turns']:5}  {r['final_mood']['interest']}/{r['final_mood']['patience']}")
    for lv in a.levels.split(","):
        rs = [r for r in ok if r["level"] == lv]
        sc = [r["overall"] for r in rs if r["overall"] is not None]
        print(f"{lv:7}: mean score {sum(sc) / len(sc) if sc else float('nan'):.1f} | meetings booked "
              f"{sum(r['outcome'] == 'meeting_booked' for r in rs)}/{len(rs)}")
    print("saved to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--personas", default="all")
    ap.add_argument("--levels", default="strong,weak")
    ap.add_argument("--max-turns", type=int, default=9)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--reps", type=int, default=1, help="calls per persona per level (outcomes vary run to run)")
    ap.add_argument("--trainee", default="groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-120b")
    ap.add_argument("--state", default="groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-120b")
    asyncio.run(main(ap.parse_args()))
