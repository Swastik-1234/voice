"""LLM-driven simulated buyer that KNOWS the ground truth and behaves according to its traits."""
from __future__ import annotations

import json

from gym.scenarios import TRAITS, Scenario

END = "[[HANGUP]]"


def caller_system_prompt(s: Scenario) -> str:
    truth = {"product": s.product, "specs": s.specs, "quantity": f"{s.quantity['value']:g} {s.quantity['unit']}",
             "delivery_city": s.city, "timeline": s.timeline, "purpose": s.purpose}
    if s.second_product:
        sp = s.second_product
        truth["second_product (only after pivot)"] = {"product": sp["product"], "specs": sp["specs"],
                                                      "quantity": f"{sp['quantity']['value']:g} {sp['quantity']['unit']}"}
    behaviours = "\n".join(f"- {TRAITS[t]}" for t in s.traits) or "- Normal, cooperative buyer."
    return f"""You are {s.name}, a small-business buyer in India. You searched IndiaMART for "{s.enquiry}" and an IndiaMART
executive is now calling you back. Role-play the BUYER on a phone call. Never reveal you are an AI.

YOUR TRUE REQUIREMENT (answer consistently with this; reveal details only when asked, 1-2 at a time):
{json.dumps(truth, ensure_ascii=False, indent=1)}

BEHAVIOUR:
{behaviours}
- If the agent reads back something that differs from your TRUE requirement, correct it.
- Answer ONLY what the agent asked in this turn. Never volunteer your whole requirement at once.
- Do NOT end the call yourself unless your behaviour says so; wait for the agent to close it.
- Speak like a real Indian buyer on the phone: short Hinglish turns (3-15 words), sometimes incomplete.

OUTPUT FORMAT - write EXACTLY like a speech-to-text transcript of you: Hindi words in Devanagari, English words
(product names, units, brands, cities) in Latin script, e.g. "हाँ जी, मुझे PVC pipe चाहिए, चार inch वाला".
Only your spoken words; no stage directions. Only after the agent has said goodbye (or your behaviour tells
you to give up), output your last words followed by {END}."""


def caller_messages(s: Scenario, dialogue: list[tuple[str, str]]) -> list[dict]:
    """dialogue: [(speaker, text)] with speaker in {"agent","caller"}; from the CALLER's point of view."""
    msgs = [{"role": "system", "content": caller_system_prompt(s)}]
    for who, text in dialogue:
        # an agent turn that was only a control tag is silence on the phone; providers reject empty messages
        msgs.append({"role": "user" if who == "agent" else "assistant", "content": text.strip() or "(silence)"})
    return msgs
