"""Dialogue state tracker + policy for buyer qualification: the lead is decided by code, the LLM only phrases it.

Why: live calls showed the model re-asking a settled quantity, asking "पीस या मशीनें?" for sewing machines,
confirming the same quantity twice and collapsing "100 से 200 kg" to one number. All four are bookkeeping errors,
and bookkeeping does not belong in a sampled text generator.

LeadState (pb.lead), one entry per field:  {"value", "status": empty|heard|confirmed|conflict, "src": caller|enquiry|
extractor, "asked": n, "readbacks": n}. Updated from the CALLER'S OWN WORDS on every turn (deterministic, ~1 ms,
in the latency path) and from the agent's previous line (what it asked, whether it read a value back). The background
LLM extractor only fills fields the caller's words did not settle; it never overrides them.

Policy (next_step): exactly one next action, in a fixed order, with the settled fields listed as "do not ask":
  conflict -> product -> up to 2 key specs -> quantity -> unit (only if the product has several units)
  -> one read-back of the quantity -> city -> timeline -> purpose (asked once, optional) -> close (a statement,
  not another confirmation).
The functions are pure (state in, state out): the speculative draft and the committed turn see identical hints.
"""
from __future__ import annotations

import copy
import re

from app.agent.entities import extract_quantities, extract_range, norm_unit, same_quantity
from app.agent.knowledge import CATALOG, match_cities, match_city, romanise_trade_words, search_catalog

FIELDS = ("product", "specs", "quantity", "city", "timeline", "purpose")
MAX_SPEC_QUESTIONS = 2

_W = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)
AFFIRM = {"हां", "हाँ", "हा", "जी", "सही", "ठीक", "बिल्कुल", "yes", "haan", "han", "ji", "sahi", "theek", "ok", "okay",
          "ओके", "correct", "right", "हम्म", "हैं", "है", "hai"}
NEGATE = {"नहीं", "नही", "ना", "nahi", "nahin", "nai", "na", "no", "galat", "गलत", "wrong", "नो"}

# what an agent line is asking about (Devanagari + Roman Hinglish + English)
TOPIC_WORDS = {
    "quantity": ("कितने", "कितना", "कितनी", "क्वांटिटी", "मात्रा", "quantity", "kitne", "kitna", "kitni", "how many", "how much"),
    "unit": ("यूनिट", "unit", "पीस या", "किलो या", "मीटर या", "टन या", "piece ya", "kg ya", "meter ya",
             "piece या", "kg या", "meter या", "ton या", "pieces या"),
    "city": ("शहर", "सिटी", "city", "shahar", "डिलीवरी कहाँ", "डिलीवरी कहां", "कहाँ चाहिए", "कहां चाहिए", "delivery kahan",
             "location", "लोकेशन", "delivery कहाँ", "delivery कहां", "delivery कहा"),
    "timeline": ("कब तक", "कब चाहिए", "कब से", "टाइमलाइन", "timeline", "kab tak", "kab chahiye", "कितने दिन", "when do",
                 "by when", "जल्दी"),
    "purpose": ("खुद के", "अपने इस्तेमाल", "रीसेल", "resale", "own use", "khud", "बेचने", "किस काम", "use karenge",
                "इस्तेमाल करेंगे", "purpose"),
}
# whole words only: "कल" (tomorrow) inside "कलकत्ता" stored "PAN India …, रांची, कलकत्ता" as the timeline (call 180050)
TIMELINE = re.compile(r"(?<![\u0900-\u097F\w])(आज|कल|परसों|हफ्ते|हफ़्ते|सप्ताह|महीने|महीना|दिन में|दिनों|अर्जेंट|तुरंत|इमीडिएट|"
                      r"today|tomorrow|week|weeks|month|months|days?|urgent|asap|immediate|turant|hafte|mahine|अगले)"
                      r"(?![\u0900-\u097F\w])", re.I)
PURPOSE = {"own_use": re.compile(r"(खुद|अपने (लिए|इस्तेमाल|यूज़|यूज)|own use|khud|apne use|factory|फैक्ट्री|कंपनी|company|"
                                 r"प्रोजेक्ट|project|साइट|site)", re.I),
           "resale": re.compile(r"(रीसेल|रिसेल|resale|resell|re-sell|बेचने|बेचना|dukaan|दुकान|shop|trading|ट्रेडिंग|डीलर|dealer|आगे बेच)", re.I)}
# words that state the purpose outright; only these may overturn a confirmed purpose unasked ("मेरी company Indore में
# है" said in passing must not)
STRONG_PURPOSE = re.compile(r"(रीसेल|रिसेल|resale|resell|re-sell|बेचने|बेचना|आगे बेच|खुद|अपने (लिए|इस्तेमाल)|own use|khud|apne use)", re.I)


def _words(text: str) -> list[str]:
    return [w.lower() for w in _W.findall(text or "")]


def affirmative(text: str) -> bool:
    w = _words(text)
    return bool(w) and len(w) <= 6 and not (set(w[:3]) & NEGATE) and sum(x in AFFIRM for x in w) >= max(1, len(w) - 2)


def negative(text: str) -> bool:
    w = _words(text)
    return bool(w) and bool(set(w[:3]) & NEGATE)


def topics(agent_text: str) -> set[str]:
    """What an agent line asks about (only question sentences count)."""
    out = set()
    for sent in re.split(r"(?<=[?।.!])\s+", agent_text or ""):
        if "?" not in sent:
            continue
        low = sent.lower()
        for topic, cues in TOPIC_WORDS.items():
            if any(c in low for c in cues):
                out.add(topic)
        if readback_value(sent):
            out.add("readback")
    return out


def readback_value(sent: str) -> dict | None:
    """'तो 35 पीस, सही है?' -> the quantity being confirmed (a question that states a number with a unit)."""
    if "?" not in sent:
        return None
    r = extract_range(sent)
    if r and r["unit"]:
        return r
    qs = [q for q in extract_quantities(sent) if q["unit"]]
    return {"value": qs[0]["value"], "unit": qs[0]["unit"]} if qs else None


def catalog_item(product: str | None) -> dict | None:
    if not product:
        return None
    for c in CATALOG:
        if c["name"] == product:
            return c
    hits = search_catalog(str(product), limit=1)
    return next((c for c in CATALOG if hits and hits[0]["score"] >= 80 and c["name"] == hits[0]["name"]), None)


def units_for(product: str | None) -> list[str]:
    item = catalog_item(product)
    return [norm_unit(u) for u in item["units"]] if item else []


def _f(value=None, status="empty", src=None) -> dict:
    return {"value": value, "status": status, "src": src, "asked": 0, "readbacks": 0}


def new_state(ctx: dict) -> dict:
    """The enquiry already tells us the product and the city: both start as 'heard' (to be confirmed by the caller)."""
    st = {k: _f() for k in FIELDS}
    item = catalog_item(ctx.get("searched"))
    if item:
        st["product"] = _f(item["name"], "heard", "enquiry")
    if ctx.get("city"):
        st["city"] = _f(ctx["city"], "heard", "enquiry")
    st["specs"]["value"] = {}
    st["turns"] = 0
    return st


def _quantity_from(text: str, product: str | None, prev: dict | None) -> dict | None:
    r = extract_range(text)
    qs = extract_quantities(text)
    if r:
        q = dict(r)
    elif qs:
        # people correct themselves at the END ("पचास? 150 पीस", "नहीं, 2500"): the last mention with a unit wins,
        # else the last number
        last = next((x for x in reversed(qs) if x["unit"]), qs[-1])
        q = {"value": last["value"], "unit": last["unit"] or next((x["unit"] for x in qs if x["unit"]), None)}
    else:
        return None
    units = units_for(product)
    if q.get("unit") and units and norm_unit(q["unit"]) not in units:
        q["unit"] = None                         # "12 पीस" of TMT bars: this product is not sold that way, ask the unit
    if not q.get("unit"):
        if len(units) == 1:
            q["unit"] = units[0]                     # sewing machines come in pieces: never ask
        elif prev and prev.get("unit"):
            q["unit"] = prev["unit"]                 # "नहीं, बीस" after "15 मीटर?": the unit stays
    return q


def _same(a: dict | None, b: dict | None) -> bool:
    if not a or not b:
        return False
    if (a.get("max") is None) != (b.get("max") is None):
        return False
    if a.get("max") is not None and abs(float(a["max"]) - float(b["max"])) > 1e-6:
        return False
    if not a.get("unit") or not b.get("unit"):
        return abs(float(a["value"]) - float(b["value"])) < 1e-6
    return same_quantity(a, b)


ALSO = re.compile(r"(?<![\u0900-\u097F\w])(भी|also|bhi|और भी)(?![\u0900-\u097F\w])", re.I)
NEG = re.compile(r"^(नहीं|नही|नहि|nahi|nahin|nai|not|no|मत)$", re.I)
TIME_UNIT = re.compile(r"^(दिन|दिनों|din|days?|हफ्ते|हफ़्ते|हफ्ता|hafte|weeks?|महीने|महीना|महीनों|mahine|months?|साल|"
                       r"saal|years?|घंटे|घंटा|ghante|hours?|मिनट|minutes?|तारीख|tarikh|date)$", re.I)


def _words_of(text: str) -> list[str]:
    return re.findall(r"[\w\u0900-\u097F]+", text or "")


RATE = re.compile(r"[\w\u0900-\u097F.]+(\s+(to|से|-)\s+[\w\u0900-\u097F.]+)?\s+[\w\u0900-\u097F²]+\s*(per|प्रति|/)\s*[\w\u0900-\u097F²]+",
                  re.I)


def _without_time_spans(text: str) -> str:
    """Numbers that are not the order quantity: "दस दिन के अंदर" is a timeline (call 163749), and "2 to 2.5 kilogram
    per centimeter" is a pressure rating, not 2-2.5 of anything (call 164447)."""
    text = RATE.sub(" ", text)
    words = _words_of(text)
    drop = {i for i in range(len(words) - 1) if TIME_UNIT.match(words[i + 1]) and extract_quantities(words[i])}
    if not drop:
        return text
    return " ".join(w for i, w in enumerate(words) if i not in drop and i - 1 not in drop)


def named_products(text: str) -> list[str]:
    """Catalogue products the caller actually NAMED: every word of an alias (3+ letters) must be in their words.
    A whole-sentence fuzzy score is not enough: "उड़ीसा का रावरकेला" scored 86 against "गत्ते का डिब्बा" (Corrugated
    Box) and "Side panel" against "LED Panel Light", and the product switched mid-call (2026-12-07 live call)."""
    from rapidfuzz import fuzz
    variants = [[w.lower() for w in _words_of(t)] for t in {text, romanise_trade_words(text)}]

    def named(said: list[str], alias: str) -> bool:
        toks = _words_of(alias.lower())
        if not toks:
            return False
        joined = f" {' '.join(said)} "
        if f" {' '.join(toks)} " in joined and len("".join(toks)) >= 3:
            return True                                  # the alias, word for word ("tmt bar", "सोलर पैनल", "rod")
        long_ = [t for t in toks if len(t) >= 3]         # else every real word of it, allowing an STT slip in long ones
        return len(long_) >= 2 and max(map(len, long_)) >= 5 and all(
            any(w == t or (len(t) >= 5 and fuzz.ratio(w, t) >= 88) for w in said) for t in long_)

    return [item["name"] for item in CATALOG
            if any(named(said, a) for said in variants for a in [item["name"], *item["aliases"]])]


def _purpose_negated(text: str, end: int) -> bool:
    """ "अपने इस्तेमाल के लिए नहीं" / "own use nahi": a negation within the next few words, before any comma or full stop."""
    after = re.split(r"[,.।?!]", text[end:], maxsplit=1)[0]
    return any(NEG.match(w) for w in _words_of(after)[:4])


def _negated_after(words: list[str], i: int, span: int = 3) -> bool:
    return any(NEG.match(w) for w in words[i + 1:i + 1 + span])


def observe(state: dict, caller_text: str, last_agent: str, ctx: dict | None = None) -> dict:
    """Pure: the state after the agent said `last_agent` and the caller answered `caller_text`."""
    st = copy.deepcopy(state)
    st["turns"] = st.get("turns", 0) + 1
    asked = topics(last_agent)
    rb = next((readback_value(s) for s in re.split(r"(?<=[?।.!])\s+", last_agent or "") if readback_value(s)), None)
    item = catalog_item(st["product"]["value"])
    spec_q = bool(item) and any(w in (last_agent or "").lower() for w in _spec_cues(item)) and "?" in (last_agent or "")
    if spec_q:
        st["specs"]["asked"] += 1
        asked.discard("quantity")
    for t in asked & set(FIELDS):
        st[t]["asked"] += 1
    if "unit" in asked:
        st["quantity"]["asked"] += 1
    yes, no = affirmative(caller_text), negative(caller_text)

    # --- product: a catalogue item named by the caller; a yes to "आपको X ही चाहिए?" confirms the enquiry's product
    hits = named_products(caller_text)
    complaint = no or "?" in caller_text          # "corrugated box कहाँ से आ गया?" is not a yes to corrugated box
    if hits and st["product"]["value"] in hits:
        if not complaint:
            st["product"]["status"] = "confirmed"
    elif hits and not complaint:
        name = hits[0]
        st["product"] = {**_f(name, "heard", "caller"), "asked": st["product"]["asked"]}
        st["specs"] = {**_f({}, "empty"), "value": {}}
        st["quantity"] = {**st["quantity"], **({"status": "heard"} if st["quantity"]["status"] == "confirmed" else {})}
    elif st["product"]["status"] == "heard" and yes and not rb and "?" in (last_agent or ""):
        st["product"]["status"] = "confirmed"        # usually the opening "X के लिए इन्क्वायरी की थी ... ?" -> "हाँ जी"
    if spec_q and len(_words(caller_text)) >= 1 and not no:
        st["specs"]["value"] = {**st["specs"]["value"], f"answer_{st['specs']['asked']}": caller_text.strip()[:80]}

    # --- quantity
    q = st["quantity"]
    if rb and q["value"] and _same(rb, q["value"]):
        q["readbacks"] += 1
    # a number answering a SPEC question ("छह kg वाला" for the pressure class, "4 इंच") is not the order quantity
    spec_answer = spec_q and not ({"unit", "readback"} & asked)     # "pressure class कितना?" is still a spec question
    prev_q = q["value"] or ({"unit": q["last_unit"]} if q.get("last_unit") else None)
    heard_q = None if spec_answer else _quantity_from(_without_time_spans(caller_text), st["product"]["value"], prev_q)
    if rb and no and not heard_q:
        unit = (q["value"] or {}).get("unit")
        st["quantity"] = {**_f(), "asked": q["asked"], "readbacks": q["readbacks"], "last_unit": unit}   # "नहीं" to the read-back
    elif rb and yes and not heard_q and q["value"]:
        q["status"] = "confirmed"
    elif heard_q:
        if q["status"] == "confirmed" and not _same(heard_q, q["value"]):
            q["conflict"] = heard_q                  # a confirmed value never changes silently
            q["status"] = "conflict"
        elif q["status"] == "conflict" and _same(heard_q, q.get("conflict")):
            st["quantity"] = {**_f(heard_q, "confirmed", "caller"), "asked": q["asked"], "readbacks": q["readbacks"]}
        elif q["status"] == "conflict" and _same(heard_q, q["value"]):
            q["status"] = "confirmed"
            q.pop("conflict", None)
        elif q["value"] and _same(heard_q, q["value"]):
            q["status"] = "confirmed"                # the caller said the same number again: that IS the confirmation
        else:
            confirmed = bool(rb and _same(rb, heard_q))          # "जी, 35 पीस" in answer to "35 पीस, सही?"
            st["quantity"] = {**_f(heard_q, "confirmed" if confirmed else "heard", "caller"),
                              "asked": q["asked"], "readbacks": q["readbacks"]}

    # --- city: the caller's own word settles it (no read-back needed); a yes to "<enquiry city> में ही?" too
    if st["city"]["value"] and "?" in (last_agent or "") and "city" not in asked:
        named = match_city(last_agent, [st["city"]["value"]])          # "डिलीवरी इंदौर में ही चाहिए?"
        if named and named[0].lower() == str(st["city"]["value"]).lower() and not rb:
            asked.add("city")
            st["city"]["asked"] += 1
    words = _words_of(caller_text)
    mentions = match_cities(caller_text, [ctx.get("city")] if ctx and ctx.get("city") else None)
    rejected = set(st["city"].get("rejected") or [])
    # "लुधियाना में नहीं चाहिए, राउरकेला में" names Ludhiana to REFUSE it (2026-12-07: the tracker confirmed it)
    said_no = {c for c, w, i in mentions if _negated_after(words, i + len(w.split()) - 1)}
    taken = [c for c, w, i in mentions if c not in said_no]
    rejected |= said_no
    if said_no:
        st["city"]["rejected"] = sorted(rejected)
    if taken:
        # several cities ("नागपुर, रांची और Calcutta") are ALL the delivery cities; "Nagpur में भी" adds one
        names = list(dict.fromkeys(taken))
        prev = [c for c in (st["city"]["value"] or "").split(", ") if c and c not in rejected] \
            if st["city"]["status"] == "confirmed" and ALSO.search(caller_text) else []
        value = ", ".join(dict.fromkeys(prev + names)) if (len(names) > 1 or prev) else names[-1]
        st["city"] = {**st["city"], "value": value, "status": "confirmed", "src": "caller"}
    elif said_no and st["city"]["value"] in said_no:
        st["city"] = {**st["city"], "value": None, "status": "empty", "src": None}   # ask the city afresh
    elif "city" in asked and yes and st["city"]["value"]:
        said = match_city(last_agent or "", [st["city"]["value"]])
        if said and said[0].lower() == str(st["city"]["value"]).lower():
            st["city"]["status"] = "confirmed"       # "डिलीवरी दिल्ली में ही चाहिए?" -> "हाँ"
    # --- timeline: the answer right after we asked, or a clear time cue anywhere
    if ("timeline" in asked and _words(caller_text) and not no) or (TIMELINE.search(caller_text)
                                                                     and st["timeline"]["status"] == "empty"):
        st["timeline"] = {**st["timeline"], "value": caller_text.strip()[:60], "status": "confirmed", "src": "caller"}
    # the LAST mention wins: "मैं खुद के लिए रखकर क्या करूंगा? मैं resale ही करूंगा" is resale (2026-12-07 live call)
    # a negated mention is not a choice: "अपने इस्तेमाल के लिए नहीं, resale के लिए" is resale
    open_q = "purpose" in asked or st["purpose"]["status"] == "empty" or st["purpose"]["src"] == "extractor"
    found = [(m.start(), kind) for kind, rx in PURPOSE.items() for m in rx.finditer(caller_text)
             if not _purpose_negated(caller_text, m.end()) and (open_q or STRONG_PURPOSE.fullmatch(m.group(0)))]
    if found:
        kind = max(found)[1]
        # the caller's own explicit words always win, even over a confirmed value and with no purpose question just
        # asked: "Resell, हां resell के लिए चाहिए" mid-call was ignored and own_use kept (calls 164447, 163749)
        if kind != st["purpose"]["value"] or st["purpose"]["status"] != "confirmed":
            st["purpose"] = {**st["purpose"], "value": kind, "status": "confirmed", "src": "caller"}
    return st


def _spec_cues(item: dict) -> list[str]:
    cues = []
    for s in item["specs"]:
        head = re.split(r"[ (/]", s)[0].lower()
        if len(head) >= 3:
            cues.append(head)
    # the agent often asks in Devanagari ("डायमीटर कितना चाहिए?"): an answer to it is a spec, not the order quantity
    return cues + ["specification", "स्पेसिफिकेशन", "टाइप", "type", "ब्रांड", "brand", "साइज़", "साइज", "size", "ग्रेड",
                   "grade", "मॉडल", "model", "कौन सा", "कौनसा", "kaun sa", "डायमीटर", "डाइमीटर", "व्यास", "मोटाई", "थिकनेस",
                   "वॉट", "वाट", "कैपेसिटी", "क्षमता", "लंबाई", "लम्बाई", "कलर", "रंग", "मिलीमीटर", "इंच", "जीएसएम", "प्लाई",
                   "वोल्टेज", "एचपी", "kva", "केवीए", "वैरायटी", "variety", "पैकिंग", "packing",
                   # the v4 voice's mixed script: English spec words in English letters
                   "diameter", "thickness", "capacity", "length", "colour", "color", "inch", "gsm", "ply", "voltage",
                   "watt", "grade", "pressure", "class"]


def merge_extractor(state: dict, slots: dict) -> dict:
    """The background LLM extractor may fill fields the caller's words did not settle; it never overrides them."""
    st = copy.deepcopy(state)
    for k in ("timeline", "purpose"):
        v = slots.get(k)
        if v not in (None, "", [], {}) and st[k]["status"] == "empty":
            st[k] = {**st[k], "value": v, "status": "heard", "src": "extractor"}
    c = slots.get("city")
    if isinstance(c, str) and c.strip() and st["city"]["status"] == "empty" and not st["city"]["value"] \
            and c.strip().lower() not in {x.lower() for x in st["city"].get("rejected") or []}:
        st["city"] = {**st["city"], "value": c.strip(), "status": "heard", "src": "extractor"}   # read back, then confirmed
    q = slots.get("quantity")
    if isinstance(q, dict) and q.get("value") is not None and st["quantity"]["value"] is None:
        # our parser missed it (a misspelt number word, "पंचास") but the extractor's value survived the grounding check
        # in state.update(): use it as heard, so it is read back like any other
        try:
            val = {"value": float(q["value"]), "unit": norm_unit(q.get("unit"))}
            if q.get("max") is not None:
                val["max"] = float(q["max"])
            st["quantity"] = {**st["quantity"], "value": val, "status": "heard", "src": "extractor"}
        except (TypeError, ValueError):
            pass
    specs = slots.get("specs")
    if isinstance(specs, dict) and specs:
        st["specs"]["value"] = {**{k: v for k, v in st["specs"]["value"].items() if not k.startswith("answer_")}, **specs}
    return st


def fmt_qty(q: dict | None) -> str:
    if not q:
        return "—"
    v = lambda x: f"{float(x):g}"
    return (f"{v(q['value'])}-{v(q['max'])}" if q.get("max") is not None else v(q["value"])) + (f" {q['unit']}" if q.get("unit") else "")


def specs_done(st: dict) -> bool:
    item = catalog_item(st["product"]["value"])
    if not item:
        return True
    real = {k: v for k, v in st["specs"]["value"].items()}
    return st["specs"]["asked"] >= MAX_SPEC_QUESTIONS or len(real) >= MAX_SPEC_QUESTIONS


def next_step(st: dict) -> tuple[str, str]:
    """(action, instruction for the LLM). Exactly one step per turn."""
    q, prod = st["quantity"], st["product"]
    item = catalog_item(prod["value"])
    units = units_for(prod["value"])
    if q["status"] == "conflict":
        return "resolve_quantity", (f"The caller earlier confirmed {fmt_qty(q['value'])} but now said {fmt_qty(q.get('conflict'))}. "
                                    f"Ask in one short question which one is correct.")
    if prod["status"] == "empty":
        return "ask_product", "Ask which product they need."
    if q["value"] is not None and q["status"] == "heard" and q["readbacks"] == 0:
        # a quantity the caller just gave is confirmed while it is fresh (unit first if it is ambiguous)
        if not q["value"].get("unit") and len(units) != 1:
            opts = " / ".join(units) if units else "kg / piece / meter"
            return "ask_unit", f"They said {fmt_qty(q['value'])} without a unit. Ask the unit ({opts})."
        rng = " (a range: keep BOTH ends, never pick one number)" if q["value"].get("max") is not None else ""
        return "readback_quantity", f"Read the quantity back ONCE as a short question: {fmt_qty(q['value'])}{rng}, सही है?"
    if q["value"] is None and q["readbacks"] > 0:
        return "ask_quantity", "The caller said the quantity you read back was wrong. Ask the correct quantity (with unit)."
    if not specs_done(st) and item:
        asked = st["specs"]["asked"]
        spec = item["specs"][min(asked, len(item["specs"]) - 1)]
        return "ask_spec", f"Ask ONE key specification of the {item['name']}: {spec}."
    if q["status"] == "empty" or q["value"] is None:
        hint = f" in {units[0]}" if len(units) == 1 else ""
        return "ask_quantity", f"Ask how many they need{hint}."
    if st["city"]["status"] != "confirmed":
        if st["city"]["value"] and st["city"]["asked"] == 0:
            return "ask_city", f"Ask if delivery is in {st['city']['value']} (one short question)."
        return "ask_city", "Ask the delivery city."
    if st["timeline"]["status"] == "empty" and st["timeline"]["asked"] < 2:
        return "ask_timeline", "Ask by when they need it."
    if st["purpose"]["status"] == "empty" and st["purpose"]["asked"] == 0:
        return "ask_purpose", "Ask if it is for their own use or for resale."
    return "close", ("Everything needed is captured. Close now: ONE sentence summary as a statement (not a question, do "
                     "not ask them to confirm again), say verified suppliers will call or WhatsApp shortly, thank them, "
                     "and end with [[END_CALL]].")


def settled(st: dict) -> list[str]:
    out = []
    if st["product"]["status"] == "confirmed":
        out.append("product")
    if st["quantity"]["status"] == "confirmed" or (st["quantity"]["value"] and st["quantity"]["readbacks"]):
        out += ["quantity", "unit"]
    elif st["quantity"]["value"] and st["quantity"]["value"].get("unit"):
        out.append("unit")
    for k in ("city", "timeline", "purpose"):
        if st[k]["status"] == "confirmed":
            out.append(k)
    if specs_done(st) and st["specs"]["asked"]:
        out.append("specs")
    return out


def directive(st: dict) -> str:
    def cell(k):
        f = st[k]
        if k == "quantity":
            v = fmt_qty(f["value"]) if f["value"] else "—"
        elif k == "specs":
            v = "; ".join(f"{a}: {b}" for a, b in f["value"].items()) or "—"
        else:
            v = f["value"] or "—"
        return f"{k}: {v} [{f['status']}]"
    action, instruction = next_step(st)
    done = settled(st)
    lines = ["LEAD FORM (kept by code from the caller's own words; this is the truth): " +
             " | ".join(cell(k) for k in FIELDS),
             f"NEXT STEP ({action}): {instruction}"]
    if done and action != "close":
        lines.append(f"SETTLED, do NOT ask or read back again: {', '.join(done)}.")
    lines.append("Ask at most ONE question in this reply. If the caller asked you something, answer it briefly first.")
    if action != "close":
        lines.append("Keep it to about 12 words: a 2-4 word acknowledgement, then the question. Do not list or repeat "
                     "the form back to the caller (the summary comes only at the close).")
    return "\n".join(lines)


def to_slots(st: dict, slots: dict) -> dict:
    """Mirror the tracker into the playbook's slot dict (the lead record, the UI and the scorecard read pb.slots)."""
    out = dict(slots)
    if st["product"]["value"]:
        out["product"] = st["product"]["value"]
    if st["quantity"]["value"]:
        q = st["quantity"]["value"]
        out["quantity"] = {k: q[k] for k in ("value", "max", "unit") if q.get(k) is not None}
    out["confirmed_quantity"] = st["quantity"]["status"] == "confirmed" or bool(st["quantity"]["value"] and st["quantity"]["readbacks"])
    out["confirmed_product"] = st["product"]["status"] == "confirmed"
    if st["city"]["status"] == "confirmed":
        out["city"] = st["city"]["value"]
    for k in ("timeline", "purpose"):
        if st[k]["value"]:
            out[k] = st[k]["value"]
    real = {k: v for k, v in st["specs"]["value"].items() if not k.startswith("answer_")}
    if real:
        out["specs"] = {**(out.get("specs") or {}), **real}
    return out
