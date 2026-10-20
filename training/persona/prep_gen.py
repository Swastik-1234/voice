"""Prepare the persona data-generation job (Kaggle, open teacher model): N randomised personas x trainee levels.

Each row has everything the generator needs, built with the SAME code the app serves: the persona system prompt
(offline script = Devanagari + Hindi number words, because the on-device voice is Kokoro), the opening line, the
private per-turn hint the persona sees offline, and the simulated trainee's system prompt.
usage: python -m training.persona.prep_gen --n 900  ->  data/persona_gen/specs.jsonl (+ upload as Kaggle dataset)
"""
import argparse
import json
import random
from pathlib import Path

from app.agent import state as call_state
from app.agent.knowledge import plan_text
from app.agent.persona_gen import ARCHETYPES, random_persona
from app.agent.playbooks import make_playbook, use_script
from gym.trainer_sim import TRAINEE

OPENINGS = {"busy": ["हाँ, बोलो, कौन?", "हाँ जी, बोलिए, जल्दी।", "हेलो, हाँ, कौन बोल रहा है?"],
            "price": ["हाँ जी, बोलो जी, कौन?", "हाँ जी नमस्ते, बताइए।"],
            "angry": ["हाँ, कौन? फिर से कोई कंपनी वाला?", "हाँ बोलो, क्या है अब?"],
            "confused": ["हेलो? जी, कौन बोल रहे हैं?", "जी, हेलो? किससे बात करनी है?"],
            "curious": ["हेलो, जी बताइए?", "हाँ जी, बोलिए, किस बारे में?"]}


def main(a):
    rng = random.Random(a.seed)
    out = Path("data/persona_gen"); out.mkdir(parents=True, exist_ok=True)
    levels = ["expert"] * 7 + ["strong"] * 5 + ["weak"] * 6          # skill mix of the simulated trainees
    rows = []
    for i in range(a.n):
        kind = list(ARCHETYPES)[i % len(ARCHETYPES)]
        persona = random_persona(rng, kind)
        pb = use_script(make_playbook("trainer", persona), "devanagari")
        opening = rng.choice(OPENINGS[kind])
        hint = call_state.hints_for_turn(pb, "", 1.0, 0)           # offline: tracker off -> default CALL STATE
        level = rng.choice(levels)
        trainee = (TRAINEE[level] + f"\n\nPLAN FACTS: {plan_text()}\n\nYou are calling {persona['name']} "
                   f"({persona['public']}). Speak Hinglish in Roman script, like a phone call. Output only what you say. "
                   "If the supplier has clearly ended the call, reply exactly [[BYE]].")
        # the live mood tracker's own prompt: generation updates interest/patience after every trainee turn, exactly
        # as the app does (with a frozen mood the teacher looped: 40% of lines repeated the previous one)
        tracker = (call_state._UPDATE_INSTRUCTIONS["trainer"] +
                   f"\nPersona hidden info for scoring: {json.dumps(persona['hidden'], ensure_ascii=False)}"
                   '\nReturn JSON: {"slots": {...all fields...}, "understanding_confidence": 0-1, '
                   '"needs_human": bool, "sentiment": "positive|neutral|negative|angry"}')
        rows.append({"id": i, "archetype": kind, "level": level, "persona": persona, "system": pb.system_prompt(),
                     "opening": opening, "hint": f"{call_state.HINT_PREFIX}\n{hint}", "trainee_system": trainee,
                     "tracker_system": tracker, "slots0": dict(pb.slots)})
    with open(out / "specs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "specs |", {k: sum(r["level"] == k for r in rows) for k in ("expert", "strong", "weak")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--seed", type=int, default=2026)
    main(ap.parse_args())
