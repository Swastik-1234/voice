"""Workflow engine: an agent's conversation flow as data, run by code. The LLM phrases each step; code decides it.

The buyer lead tracker (app/agent/tracker.py) proved the idea on one hand-built form. This is the general form:
an ordered list of typed FIELDS plus STEPS that are not questions (a pitch, a summary), each with a gate.

Spec (agent config "workflow", or the built-in one for its kind):
  {"fields": [{"name", "type": text|number|enum|datetime, "ask": what to ask, "cues": words the agent uses when it
               asks, "options": {value: [keywords]} for enums, "required": bool, "confirm": bool (read back once),
               "after": a step name that must be done first, "max_asks": 2}],
   "steps": [{"name": "pitch", "after_fields": [...], "say": instruction, "done_when": [words that show it was said]}],
   "close": {"say": instruction, "tag": "MEETING_BOOKED"}}

State (pure dicts, so the speculative draft and the committed turn see the same thing):
  {"fields": {name: {"value", "status": empty|heard|confirmed, "asked", "readbacks"}}, "steps": {name: done},
   "turns"}

Policy, one step per turn: a field whose answer is due a read-back -> the first unanswered field in order whose gate
is open (asked at most max_asks; an optional one is skipped after that) -> a step whose fields are done -> close.
"""
from __future__ import annotations

import copy
import re

from app.agent.entities import extract_quantities

_W = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)
AFFIRM = {"हां", "हाँ", "हा", "जी", "सही", "ठीक", "बिल्कुल", "yes", "haan", "han", "ji", "sahi", "theek", "ok", "okay",
          "ओके", "correct", "done", "pakka", "पक्का", "चलेगा", "chalega"}
NEGATE = {"नहीं", "नही", "ना", "nahi", "nahin", "nai", "na", "no", "galat", "गलत", "wrong", "नो", "mat", "मत"}
DAY_TIME = re.compile(
    r"(सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"somvar|mangalvar|budhvar|guruvar|shukravar|shanivar|ravivar|कल|परसों|आज|kal|parson|aaj|tomorrow|today|"
    r"\d{1,2}\s*(?:बजे|baje|am|pm|a\.m\.|p\.m\.)|सुबह|शाम|दोपहर|subah|shaam|dopahar|morning|evening|afternoon|"
    r"अगले हफ्ते|next week|\d{1,2}\s*(?:तारीख|tarikh|tareekh))", re.I)


def _words(t: str) -> list[str]:
    return [w.lower() for w in _W.findall(t or "")]


def affirmative(t: str) -> bool:
    w = _words(t)
    return bool(w) and len(w) <= 6 and not (set(w[:3]) & NEGATE) and any(x in AFFIRM for x in w)


def negative(t: str) -> bool:
    w = _words(t)
    return bool(w) and bool(set(w[:3]) & NEGATE)


# ------------------------------------------------------------------ built-in specs
SELLER_WORKFLOW = {
    "fields": [
        {"name": "products", "type": "text", "ask": "what they sell (their main products)",
         "cues": ["क्या बेचते", "कौन से प्रोडक्ट", "kya bechte", "products", "प्रोडक्ट्स", "क्या बनाते", "kya banate"], "required": True},
        {"name": "lead_source", "type": "enum", "ask": "where their buyers come from today",
         "cues": ["कहाँ से", "कहां से", "kahan se", "buyers", "ग्राहक", "customers", "enquiry kahan"],
         "options": {"indiamart": ["indiamart", "इंडियामार्ट", "india mart"], "justdial": ["justdial", "जस्टडायल", "just dial"],
                     "referral": ["reference", "रेफरेंस", "पहचान", "jaan pehchan", "word of mouth", "पुराने ग्राहक", "purane"],
                     "offline": ["दुकान", "dukaan", "market", "मार्केट", "walk in", "खुद आते", "dealer", "डीलर", "exhibition"],
                     "online_other": ["amazon", "flipkart", "website", "वेबसाइट", "instagram", "facebook", "tradeindia"]},
         "required": True},
        {"name": "monthly_enquiries", "type": "number", "ask": "how many enquiries they get in a month",
         "cues": ["कितनी इन्क्वायरी", "कितने इन्क्वायरी", "kitni enquiry", "kitne enquiry", "महीने में", "mahine mein", "per month"],
         "required": False, "max_asks": 1},
        {"name": "pain_point", "type": "text", "ask": "what is not working for them today (their biggest problem with getting buyers)",
         "cues": ["दिक्कत", "problem", "परेशानी", "pareshani", "dikkat", "चैलेंज", "challenge", "क्या नहीं"], "required": False,
         "max_asks": 1},
        {"name": "meeting_time", "type": "datetime", "ask": "a specific day and time for a short meeting",
         "cues": ["कब मिल", "मीटिंग", "meeting", "kab mil", "किस दिन", "kis din", "समय", "time"],
         "required": True, "confirm": True, "after": "pitch", "max_asks": 3},
    ],
    "steps": [{"name": "pitch", "after_fields": ["products", "lead_source", "monthly_enquiries", "pain_point"],
               "say": "PITCH NOW, as a statement, using this APPROVED benefit (you may shorten it, link it to what they "
                      "said: {products}; problem: {pain_point}; but add no other promise, number or outcome): "
                      "\"{claim}\" Two sentences at most.",
               "done_when": ["plan", "प्लान", "buylead", "बायलीड", "subscription", "सब्सक्रिप्शन", "verified", "वेरिफाइड"]}],
    "close": {"say": "Confirm the meeting day and time in ONE sentence, thank them, and end with [[MEETING_BOOKED]].",
              "tag": "MEETING_BOOKED"},
}
BUILTIN = {"seller_pitch": SELLER_WORKFLOW}


def validate(spec: dict) -> list[str]:
    errs = []
    names = set()
    for f in spec.get("fields") or []:
        if not f.get("name") or f.get("type") not in ("text", "number", "enum", "datetime"):
            errs.append(f"field {f.get('name')!r}: needs a name and a type text|number|enum|datetime")
        if f.get("type") == "enum" and not isinstance(f.get("options"), dict):
            errs.append(f"field {f.get('name')!r}: an enum needs options {{value: [keywords]}}")
        names.add(f.get("name"))
    steps = {s.get("name") for s in spec.get("steps") or []}
    for f in spec.get("fields") or []:
        if f.get("after") and f["after"] not in steps:
            errs.append(f"field {f['name']!r}: 'after' names an unknown step {f['after']!r}")
    for s in spec.get("steps") or []:
        bad = set(s.get("after_fields") or []) - names
        if bad:
            errs.append(f"step {s.get('name')!r}: unknown fields {sorted(bad)}")
    if not spec.get("fields"):
        errs.append("a workflow needs at least one field")
    return errs


# ------------------------------------------------------------------ state
def new_state(spec: dict) -> dict:
    return {"fields": {f["name"]: {"value": None, "status": "empty", "asked": 0, "readbacks": 0} for f in spec["fields"]},
            "steps": {s["name"]: False for s in spec.get("steps") or []}, "turns": 0}


def _asked(spec: dict, agent_text: str) -> list[str]:
    """Fields the agent's last line asked about (question sentences only)."""
    out = []
    for sent in re.split(r"(?<=[?।.!])\s+", agent_text or ""):
        if "?" not in sent:
            continue
        low = sent.lower()
        for f in spec["fields"]:
            if any(c.lower() in low for c in f.get("cues") or []):
                out.append(f["name"])
    return out


def _extract(f: dict, text: str, was_asked: bool):
    low = (text or "").lower()
    t = f["type"]
    if t == "enum":
        hits = [v for v, kws in f["options"].items() if any(k.lower() in low for k in kws)]
        return hits[0] if len(hits) == 1 else (hits if hits else None)
    if t == "number":
        qs = extract_quantities(text)
        if qs:
            return qs[-1]["value"]
        m = re.search(r"\d+", text or "")
        return float(m.group()) if (m and was_asked) else None
    if t == "datetime":
        hits = DAY_TIME.findall(text or "")
        return text.strip()[:80] if hits else None
    # text: whatever they said right after we asked (but not a bare yes/no/hmm)
    w = _words(text)
    if was_asked and len(w) >= 2 and not (len(w) <= 3 and (affirmative(text) or negative(text))):
        return text.strip()[:120]
    return None


def observe(spec: dict, state: dict, caller_text: str, last_agent: str) -> dict:
    """The state after the agent said `last_agent` and the caller answered. What the agent was doing is known from the
    policy itself (the step it was told to take, recomputed from the previous state), with keyword cues as a fallback
    for when it strayed from the plan."""
    st = copy.deepcopy(state)
    st["turns"] += 1
    prev_action = next_step(spec, state)[0] if last_agent else ""
    asked = set(_asked(spec, last_agent))
    if prev_action.startswith("ask_") and "?" in (last_agent or ""):
        asked.add(prev_action[4:])
    for n in asked:
        st["fields"][n]["asked"] += 1
    low_agent = (last_agent or "").lower()
    for s in spec.get("steps") or []:
        said = prev_action == f"step_{s['name']}" and len(_words(last_agent)) >= 6
        # keyword evidence only counts once the step is due (the greeting "paid plans" is not the pitch)
        due = all(_done(spec, state, n) for n in s.get("after_fields") or [])
        if not st["steps"][s["name"]] and (said or (due and any(w.lower() in low_agent for w in s.get("done_when") or []))):
            st["steps"][s["name"]] = True
    for f in spec["fields"]:
        cur = st["fields"][f["name"]]
        if prev_action == f"confirm_{f['name']}":            # the caller is answering our read-back of this field
            cur["readbacks"] += 1
            if negative(caller_text):
                corrected = _extract(f, caller_text, True)
                cur.update(value=corrected, status="heard" if corrected else "empty")
                if corrected:
                    cur["readbacks"] = 0                       # a new value is read back once more
            elif affirmative(caller_text) or _extract(f, caller_text, False) == cur["value"]:
                cur["status"] = "confirmed"
            else:
                v = _extract(f, caller_text, False)
                if v:
                    cur.update(value=v, status="heard", readbacks=0)
                else:
                    cur["status"] = "confirmed"                # moved on without objecting: accepted
            continue
        v = _extract(f, caller_text, f["name"] in asked)
        if v is not None and v != []:
            cur["value"] = v
            cur["status"] = "heard" if f.get("confirm") else "confirmed"
    return st


# ------------------------------------------------------------------ policy
def _done(spec: dict, st: dict, name: str) -> bool:
    f = next(x for x in spec["fields"] if x["name"] == name)
    c = st["fields"][name]
    return c["status"] != "empty" or c["asked"] >= f.get("max_asks", 2)


def _fill(text: str, st: dict) -> str:
    """{field} placeholders in a step's instruction -> what the caller said (or a neutral word)."""
    def val(n):
        if n == "claim":
            from app.agent.claims import pick_claim
            f = st["fields"]
            return pick_claim((f.get("pain_point") or {}).get("value"), (f.get("lead_source") or {}).get("value"))["text"]
        v = (st["fields"].get(n) or {}).get("value")
        return ", ".join(v) if isinstance(v, list) else (str(v) if v not in (None, "") else "—")
    return re.sub(r"\{(\w+)\}", lambda m: val(m.group(1)), text)


def _gate_open(f: dict, st: dict) -> bool:
    return not f.get("after") or st["steps"].get(f["after"], False)


def next_step(spec: dict, st: dict) -> tuple[str, str]:
    F = {f["name"]: f for f in spec["fields"]}
    for f in spec["fields"]:                                   # 1. a value waiting to be read back
        c = st["fields"][f["name"]]
        if f.get("confirm") and c["status"] == "heard" and c["readbacks"] == 0:
            return f"confirm_{f['name']}", (f"Read it back ONCE as a short question: {c['value']} — ठीक है? "
                                            f"(confirm {f['name'].replace('_', ' ')})")
    for s in spec.get("steps") or []:                          # 2. a step whose fields are in
        if not st["steps"][s["name"]] and all(_done(spec, st, n) for n in s.get("after_fields") or []):
            pending_before = [f for f in spec["fields"] if not f.get("after") and st["fields"][f["name"]]["status"] == "empty"
                              and st["fields"][f["name"]]["asked"] < f.get("max_asks", 2) and f.get("required")]
            if not pending_before:
                return f"step_{s['name']}", _fill(s["say"], st)
    for f in spec["fields"]:                                   # 3. the next question
        c = st["fields"][f["name"]]
        if c["status"] != "empty" or not _gate_open(f, st):
            continue
        if c["asked"] >= f.get("max_asks", 2):
            continue                                           # asked enough: move on (optional or not)
        return f"ask_{f['name']}", f"Ask {f['ask']}. One short question."
    for s in spec.get("steps") or []:                          # 4. a step still owed
        if not st["steps"][s["name"]]:
            return f"step_{s['name']}", _fill(s["say"], st)
    missing = [f["name"] for f in spec["fields"] if f.get("required") and st["fields"][f["name"]]["status"] == "empty"]
    if missing:
        return "close_without", ("You could not get " + ", ".join(m.replace("_", " ") for m in missing) +
                                 ". Offer to send the details on WhatsApp and close politely with [[WHATSAPP]].")
    close = spec.get("close") or {}
    return "close", close.get("say", "Thank them and close the call.")


def settled(spec: dict, st: dict) -> list[str]:
    return [f["name"] for f in spec["fields"] if st["fields"][f["name"]]["status"] == "confirmed" or
            (st["fields"][f["name"]]["status"] == "heard" and not f.get("confirm"))]


def directive(spec: dict, st: dict) -> str:
    cells = " | ".join(f"{n.replace('_', ' ')}: {c['value'] if c['value'] not in (None, '') else '—'} [{c['status']}]"
                       for n, c in st["fields"].items())
    steps = ", ".join(f"{n} {'done' if d else 'not yet'}" for n, d in st["steps"].items())
    action, instruction = next_step(spec, st)
    lines = [f"CALL PLAN (kept by code from what the caller said; this is the truth): {cells}" + (f" | steps: {steps}" if steps else ""),
             f"NEXT STEP ({action}): {instruction}"]
    done = settled(spec, st)
    if done and not action.startswith("close"):
        lines.append("ALREADY KNOWN, do NOT ask again: " + ", ".join(d.replace("_", " ") for d in done) + ".")
    if action.startswith("step_"):
        lines.append("Do NOT ask any question in this reply: say it and stop. (If they just asked you something or raised "
                     "an objection, answer it in one sentence first.)")
    else:
        lines.append("Ask at most ONE question in this reply. If they asked you something or raised an objection, answer it "
                     "briefly first, then do the next step.")
    return "\n".join(lines)


def to_seller_slots(st: dict, slots: dict) -> dict:
    """Mirror the seller workflow into the playbook's slot dict (lead record, follow-up draft, actions read it)."""
    f = st["fields"]
    out = dict(slots)
    if f["products"]["value"]:
        out["products"] = f["products"]["value"]
    if f["lead_source"]["value"]:
        v = f["lead_source"]["value"]
        out["current_lead_sources"] = v if isinstance(v, str) else ", ".join(v)
    if f["monthly_enquiries"]["value"] is not None:
        out["monthly_enquiries"] = f["monthly_enquiries"]["value"]
    if f["pain_point"]["value"]:
        out["pain_points"] = list(dict.fromkeys((out.get("pain_points") or []) + [f["pain_point"]["value"]]))
    if f["meeting_time"]["status"] == "confirmed":
        out["next_step"] = f"meeting: {f['meeting_time']['value']}"
    return out
