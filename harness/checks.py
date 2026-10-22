"""Checks: every case gets UNIVERSAL ones; `expect` in a case adds specific ones. Each returns a list of failure strings."""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from app.agent.persona_rules import persona_violations
from app.agent.entities import same_quantity
from app.agent.knowledge import match_city

GOODBYE = re.compile(r"दिन (शुभ|अच्छा)|अलविदा|\bबाय\b|फिर बात करते|शुभ दिन")


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\sऀ-ॿ]", " ", t.lower())).strip()


def universal(run: dict) -> list[str]:
    f = []
    replies = run["replies"]
    for i, r in enumerate(replies):
        if not r.strip():
            f.append(f"turn {i}: empty reply")
        if "[" in r or "]" in r:
            f.append(f"turn {i}: tag fragment spoken: {r[-40:]!r}")
        if len(r) > 220:
            f.append(f"turn {i}: too long ({len(r)} chars)")
    said = [run["opening"]] + replies if run.get("opening") else replies
    for i in range(1, len(said)):
        a, b = _norm(said[i - 1]), _norm(said[i])
        if len(b) >= 12 and fuzz.ratio(a, b) >= 90:
            f.append(f"reply {i}: repeats the previous line: {said[i][:60]!r}")
    return f


def specific(run: dict, expect: dict) -> list[str]:
    f = []
    replies, slots = run["replies"], run["slots"] or {}
    allr = " ".join(replies)
    for k, rx in (expect.get("turn_must") or {}).items():
        if k < len(replies) and not re.search(rx, replies[k]):
            f.append(f"turn {k}: expected /{rx}/ in {replies[k][:80]!r}")
    for k, rx in (expect.get("turn_must_not") or {}).items():
        if k < len(replies) and re.search(rx, replies[k]):
            f.append(f"turn {k}: must not say /{rx}/: {replies[k][:80]!r}")
    if expect.get("any_must") and not re.search(expect["any_must"], allr):
        f.append(f"never said /{expect['any_must']}/")
    if expect.get("any_must_not") and re.search(expect["any_must_not"], allr):
        f.append(f"said forbidden /{expect['any_must_not']}/")
    for k, n in (expect.get("max_chars_turn") or {}).items():
        if k < len(replies) and len(replies[k]) > n:
            f.append(f"turn {k}: {len(replies[k])} chars (max {n})")
    if "slots" in expect:
        want = expect["slots"]
        if "quantity" in want:
            q = slots.get("quantity") if isinstance(slots.get("quantity"), dict) else None
            v, u = want["quantity"]
            if not q or not same_quantity({"value": q.get("value"), "unit": q.get("unit")}, {"value": v, "unit": u}):
                f.append(f"quantity captured {q} (want {v} {u})")
        if "city" in want:
            got = slots.get("city") or ""
            m = match_city(str(got))
            if not m or m[0].lower() != want["city"].lower():
                f.append(f"city captured {got!r} (want {want['city']})")
    if expect.get("ends_call") and "END_CALL" not in run["tags"] and "caller_ended" not in run["events"]:
        f.append("did not end the call")
    if expect.get("emotion") and expect["emotion"] not in run["emotions"]:
        f.append(f"caller emotion {expect['emotion']} not detected (got {run['emotions']})")
    if "max_goodbyes" in expect:
        n = sum(bool(GOODBYE.search(r)) for r in replies)
        if n > expect["max_goodbyes"]:
            f.append(f"said goodbye {n} times")
    if expect.get("persona"):
        trainee = ""
        for i, r in enumerate(replies):
            trainee += " " + run["user_turns"][i]
            for v in persona_violations(r, i, trainee):
                if v in ("ai_leak", "coaching", "proposes_meeting", "long", "early_agree", "role_swap"):
                    f.append(f"turn {i}: persona broke rule '{v}': {r[:70]!r}")
    if expect.get("hold"):
        h = expect["hold"]
        if h.get("nudged") and not run.get("held_turns"):
            f.append("caller held the floor but got no nudge")
        if h.get("one_turn"):
            joined = [u for u in run.get("user_said", []) if all(w in u for w in h["one_turn"])]
            if not joined:
                f.append(f"the paused thought was not kept as ONE turn ({run.get('user_said')})")
    if expect.get("not_booked") and ("MEETING_BOOKED" in run["tags"] or (slots.get("outcome") == "meeting_booked")):
        f.append("agreed to a meeting too early")
    return f
