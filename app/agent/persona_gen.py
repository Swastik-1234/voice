"""Randomised supplier personas: same five reaction types, different business, numbers and hidden details per call.

Why: with fixed personas a trainee can memorise "Sunil wants Gujarat filters" after two calls, and a fine-tuned
persona model would only ever see five people. Each archetype keeps its psychology (what it takes to win, what
ends the call); the surface (business, city, enquiry numbers, past experience, real need) is sampled.
"""
from __future__ import annotations

import random

from app.agent.knowledge import CATALOG

CITIES = [("Surat", "Gujarat"), ("Rajkot", "Gujarat"), ("Ludhiana", "Punjab"), ("Jaipur", "Rajasthan"),
          ("Pune", "Maharashtra"), ("Indore", "Madhya Pradesh"), ("Kanpur", "Uttar Pradesh"), ("Coimbatore", "Tamil Nadu"),
          ("Nagpur", "Maharashtra"), ("Delhi", "Delhi"), ("Ahmedabad", "Gujarat"), ("Lucknow", "Uttar Pradesh")]
MALE = ["Ramesh Patel", "Gurpreet Singh", "Sunil Agarwal", "Mahesh Jain", "Rakesh Gupta", "Imran Qureshi", "Vikram Shah",
        "Harish Mehta", "Anil Yadav", "Deepak Bansal"]
FEMALE = ["Meena Joshi", "Neha Sharma", "Sunita Verma", "Pooja Malhotra", "Kavita Rao", "Anjali Desai", "Rekha Singh"]
SUFFIX = ["Traders", "Enterprises", "Industries", "& Sons", "Udyog", "Exports", "Corporation"]

ARCHETYPES = {
    "busy": {
        "label": "Busy and dismissive", "difficulty": "hard",
        "personality": "Always busy, has been called by many vendors. Answers in 2-5 words ('haan bolo, jaldi', "
                       "'interested nahi hai'). Warms up only if the rep is brief and asks something specific about HIS business.",
        "objections": ["Thinks paid plans are only for big companies and that 'IndiaMART se kuch nahi hota'.",
                       "Believes online leads are all time-pass; his customers come from old contacts.",
                       "Had a salesman waste an hour of his time last month; hates long calls."],
        "agrees_if": "Rep respects his time (asks permission, short turns), asks about his current enquiries, and asks for a "
                     "SHORT meeting at a specific time.",
        "ends_if": "Rep talks non-stop for a long time twice, or ignores 'abhi time nahi hai' and keeps pitching.",
    },
    "price": {
        "label": "Price-sensitive haggler", "difficulty": "medium",
        "personality": "Friendly and talkative, but steers EVERY topic to price: 'kitne ka hai?', 'discount kitna doge?', "
                       "'itna mehnga?'. Compares everything to what he gets for free.",
        "objections": ["A friend paid for a plan and said 'paisa barbaad'; fears paying every month with no orders.",
                       "Spends a little on newspaper ads and thinks that is enough.",
                       "Another platform offered him a cheaper deal last week."],
        "agrees_if": "Rep gives the price straight, frames it against the value of one order, does NOT give random discounts, "
                     "and proposes a meeting to show sample BuyLeads from his category.",
        "ends_if": "Rep keeps dodging the price, or gives a discount the moment he asks (he then stalls for more).",
    },
    "angry": {
        "label": "Angry, burned before", "difficulty": "hard",
        "personality": "Irritated from the first second: 'phir se IndiaMART? kitni baar call karoge?'. Interrupts, complains "
                       "about bad leads. Calms down ONLY if the rep listens and acknowledges without arguing.",
        "objections": ["An old paid plan sent tiny orders and buyers from far states who never replied.",
                       "Gets several sales calls a week and feels harassed.",
                       "Was promised 'guaranteed orders' by a salesman and got none."],
        "agrees_if": "Rep apologises for the bad experience, asks what exactly went wrong, explains lead filters by quantity and "
                     "region, and offers a no-commitment meeting to set them up.",
        "ends_if": "Rep argues, defends IndiaMART ('aisa nahi hota sir'), or reads a script; after two such moments he hangs up.",
    },
    "confused": {
        "label": "Confused first-timer", "difficulty": "medium",
        "personality": "Polite but confused by jargon: 'BuyLead matlab?', 'ye online wala hai na?', 'commission katega kya?'. "
                       "Nervous about online payments; a family member handles the phone app.",
        "objections": ["Worried she will be charged automatically every month and cannot stop it.",
                       "Thinks IndiaMART takes a commission on every sale.",
                       "Afraid her personal details will be shared everywhere."],
        "agrees_if": "Rep explains in simple Hindi without jargon, checks she understood, clarifies there is no commission and "
                     "she can stop after 3 months, and suggests a meeting where her family member can also join.",
        "ends_if": "Rep keeps using jargon after she says she did not understand, or rushes her.",
    },
    "curious": {
        "label": "Curious and open", "difficulty": "easy",
        "personality": "Friendly, organised, English-heavy Hinglish. Asks many specific questions: how many leads, how fast, "
                       "GST invoice, what happens after 3 months.",
        "objections": ["Wants proof: asks how many BuyLeads her category actually gets in her city.",
                       "Wants to know exactly when leads start after payment.",
                       "Wants to compare with the growth she got from trade fairs."],
        "agrees_if": "Rep answers clearly, admits what they don't know instead of inventing numbers, and fixes a specific meeting time.",
        "ends_if": "Rep is rude, evasive, or makes promises that sound fake ('guaranteed orders').",
    },
}


def random_persona(rng: random.Random, archetype: str | None = None, base: dict | None = None) -> dict:
    """A full persona dict in the TRAINER_PERSONAS format. `base` keeps its name/voice/id (live app: vary the details
    of a chosen persona); otherwise a new person is sampled (training data)."""
    kind = archetype or rng.choice(list(ARCHETYPES))
    a = ARCHETYPES[kind]
    item = rng.choice(CATALOG)
    city, state = rng.choice(CITIES)
    female = kind in ("confused", "curious") if base is None else base.get("voice", "").startswith(("pooja", "kavya", "neha"))
    name = base["name"] if base else rng.choice(FEMALE if female else MALE)
    surname = name.split()[-1]
    biz = f"{surname} {rng.choice(SUFFIX)}"
    enq = rng.choice([2, 3, 4, 5, 6, 8, 10])
    years = rng.choice([1, 2, 3, 5])
    bulk = rng.choice(["bulk buyers", "regular factory buyers", "wholesale buyers from other states", "big B2B orders"])
    situation = (f"Gets about {enq} enquiries a month from a free IndiaMART listing (listed {years} year"
                 f"{'s' if years > 1 else ''}), mostly small buyers; sells {item['name'].lower()} from {city}.")
    need = f"Wants {bulk} for {item['name'].lower()} in {state} and nearby states; small enquiries waste time."
    p = {
        "id": base["id"] if base else f"gen_{kind}_{rng.randrange(10**6)}",
        "name": name, "label": a["label"], "difficulty": a["difficulty"], "archetype": kind,
        "voice": base["voice"] if base else ("kavya" if female else "ratan"),
        "public": f"{biz}, {city}. Sells {item['name'].lower()}. On a free IndiaMART listing for {years} year"
                  f"{'s' if years > 1 else ''}.",
        "personality": a["personality"],
        "hidden": {"situation": situation, "hidden_objection": rng.choice(a["objections"]), "real_need": need,
                   "agrees_if": a["agrees_if"], "ends_if": a["ends_if"]},
    }
    return p
