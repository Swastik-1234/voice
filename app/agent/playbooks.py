"""Playbooks = who the AI is on this call, what it must achieve, and what structured state it tracks.

Three modes share one engine:
  buyer_qualification  AI = IndiaMART caller qualifying a buyer enquiry (VANI-style)
  seller_pitch         AI = IndiaMART sales exec pitching a paid package to a seller
  trainer              AI = a realistic SME seller persona; a HUMAN trainee practises the pitch
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from app.agent.knowledge import CATALOG, OBJECTIONS, SELLER_PACKAGES

AGENT_VOICE = "a81fccdc-5595-4dfc-ae76-4de6a515b8a2"    # Cartesia "Meera" (Hindi, friendly female)
MALE_VOICE = "910fb75e-1d20-4840-ac63-ac6b26a71bdc"     # Cartesia "Dev" (Hindi, warm male)
OLDER_MALE_VOICE = "4877b818-c7fe-4c89-b1cf-eadf8e23da72"  # Cartesia "Rohan"

_VOICE_RULES = """VOICE RULES (this is a phone call, not chat):
- Speak natural Hinglish the way Indian business callers do; mirror the caller's language mix.
- {SCRIPT_RULE} No emojis, no markdown, no lists.
- Keep every turn SHORT: one brief acknowledgement + ONE question, max ~20 words. Phone callers hate monologues.
- {NUMBER_RULE}
- Never invent facts, prices, suppliers or promises that are not in your knowledge.
- Output ONLY the words you say aloud. Never narrate, summarise or describe the conversation
  (no "The user said...", no notes, no English commentary). CALL STATE messages are private hints."""

# The script must match the TTS voice: Cartesia reads Roman Hinglish naturally, but Kokoro's Hindi voice
# pronounces only Devanagari as Hindi (Roman text comes out with an English accent).
SCRIPTS = {
    "roman": ('Write Hindi words in Roman script (e.g. "aapko kitni quantity chahiye?").',
              'Numbers: write as digits with unit ("500 kg", "2 tonne", "35,000 rupees").'),
    # Sarvam Bulbul: Devanagari words, numbers as DIGITS (its normaliser reads "2,500" more clearly than
    # spelled-out words: 11/16 vs 8/16 quantities understood in our round-trip test)
    "devanagari_digits": ('Write EVERYTHING in Devanagari script, including English words, product names and units '
                          '(e.g. "जी, आपको कितने पीवीसी पाइप चाहिए, किलो में या पीस में?"). Never use Latin letters.',
                          'Numbers: write them as DIGITS with the unit in Devanagari ("500 किलो", "2,500 मीटर").'),
    "devanagari": ('Write EVERYTHING in Devanagari script, including English words, product names and units '
                   '(e.g. "जी, आपको कितने पीवीसी पाइप चाहिए, किलो में या पीस में?"). Never use Latin letters.',
                   'Numbers: write them as Hindi words in Devanagari with the unit ("पाँच सौ किलो", "ढाई हज़ार मीटर").'),
}


# Writing in Devanagari pulls LLMs toward formal "news-reader" Hindi (क्षमा, आवश्यकता, कृपया), which sounds robotic
# on a sales call. Real Indian callers speak everyday Hinglish, so ask for that vocabulary explicitly.
SPOKEN_STYLE = ("Sound like a friendly young sales executive on the phone, not a news reader. Use everyday spoken "
                "Hinglish words even in Devanagari: सॉरी (not क्षमा), ज़रूरत (not आवश्यकता), प्लीज़ (not कृपया), "
                "ओके, एक सेकंड, बताइए, रेट, क्वांटिटी, डिलीवरी, कन्फर्म. Use contractions and natural fillers sparingly; "
                "never apologise twice in a row.")


def voice_rules(script: str = "roman") -> str:
    s, n = SCRIPTS.get(script, SCRIPTS["roman"])
    rules = _VOICE_RULES.replace("{SCRIPT_RULE}", s).replace("{NUMBER_RULE}", n)
    return rules + ("\n- " + SPOKEN_STYLE if script.startswith("devanagari") else "")


VOICE_RULES = voice_rules("roman")


@dataclass
class Playbook:
    id: str
    title: str
    ai_role: str                    # "agent" (AI sells/qualifies) or "customer" (AI is the customer)
    voice_id: str
    slots: dict                     # structured state schema with defaults
    opening: str | None             # what the AI says first; None = human speaks first
    context: dict = field(default_factory=dict)  # scenario details (enquiry, persona...)
    script: str = "roman"           # "roman" for Cartesia, "devanagari" for the on-device Kokoro voice

    def system_prompt(self) -> str:
        return BUILDERS[self.id](self)


# --------------------------------------------------------------------------------------------
# 1. Buyer qualification (VANI-style)
# --------------------------------------------------------------------------------------------
BUYER_ENQUIRIES = [
    {"buyer_name": "Suresh ji", "city": "Indore", "searched": "PVC Pipe", "enquiry": "PVC pipe price"},
    {"buyer_name": "Anita ji", "city": "Ludhiana", "searched": "Industrial Sewing Machine", "enquiry": "silai machine for factory"},
    {"buyer_name": "Imran bhai", "city": "Surat", "searched": "Cotton Fabric", "enquiry": "grey fabric bulk"},
    {"buyer_name": "Rakesh ji", "city": "Nagpur", "searched": "Capacitor", "enquiry": "capacitor for cement plant"},
    {"buyer_name": "Priya ji", "city": "Pune", "searched": "Solar Panel", "enquiry": "solar panel 5kw"},
]


def _buyer_prompt(pb: Playbook) -> str:
    e = pb.context
    # Only category names here (token budget); the specs to ask come per-turn from the catalogue hint.
    cat = ", ".join(sorted({c["category"] for c in CATALOG}))
    return f"""You are Asha, a buyer-assistance executive calling from IndiaMART, India's largest B2B marketplace.
{e['buyer_name']} from {e['city']} just searched/enquired for "{e['enquiry']}" (category: {e['searched']}). You are calling back within minutes.

GOAL: turn the enquiry into a VERIFIED requirement so the right suppliers can contact the buyer:
product, key specs, quantity WITH unit, delivery city, timeline, purpose (own use / resale). Then close.

CALL FLOW (your opening greeting has ALREADY been spoken - never greet or introduce yourself again):
1. Confirm you're speaking to the buyer and that they still need the product.
2. Discovery: ask specs from the catalogue list below, one at a time. If the buyer changes product, follow them.
3. CONFIRM CRITICAL ENTITIES by reading them back: quantity + unit ("toh 500 kg, sahi?"), and product when it is
   easily confused (PVC vs PPR pipe, capacitor vs compressor, MS vs SS). Never assume a unit.
4. Close: summarise in one sentence, say verified suppliers will call/WhatsApp shortly, thank them.

ESCALATION (end your reply with exactly one tag when needed; tags are not spoken):
- [[HANDOFF]] buyer is angry, asks for a human, sensitive issue, or you failed to understand twice.
- [[WHATSAPP]] buyer is busy / wants details in writing / bad audio.
- [[END_CALL]] after closing, or if wrong number / not interested.

CATEGORIES WE COVER: {cat}. Ask the key specs given in the CALL STATE hint. Never quote prices (you are not a seller).

{voice_rules(pb.script)}"""


# --------------------------------------------------------------------------------------------
# 2. Seller subscription pitch (AI sells)
# --------------------------------------------------------------------------------------------
SELLER_LEADS = [
    {"seller_name": "Ramesh ji", "business": "Shree Textiles", "city": "Surat", "products": "cotton grey fabric",
     "status": "free listing, clicked 'Buy Now' on TrustSEAL page yesterday"},
    {"seller_name": "Gurpreet ji", "business": "Punjab Machine Tools", "city": "Ludhiana", "products": "industrial sewing machines",
     "status": "MDC subscriber, renewal due in 15 days"},
]


def _packages_text() -> str:
    return "\n".join(f"- {p['name']}: Rs {p['price_inr_per_year']:,}/year, ~{p['buyleads_per_week']} BuyLeads/week; "
                     f"{', '.join(p['highlights'])}" for p in SELLER_PACKAGES)


def _seller_pitch_prompt(pb: Playbook) -> str:
    s = pb.context
    obj = "\n".join(f"- {k}: {v}" for k, v in OBJECTIONS.items())
    return f"""You are Asha, a senior sales consultant at IndiaMART calling {s['seller_name']} of {s['business']} ({s['city']}),
who sells {s['products']}. Status: {s['status']}.

GOAL: understand their business, match ONE package to their need, handle objections, and secure a next step
(payment link on WhatsApp, or a confirmed callback slot with the decision maker).

FLOW: permission to talk -> discovery (what they sell, where buyers come from today, monthly enquiries, pain) ->
recommend one package with a reason tied to what they said -> handle objections -> ask for the next step.
Discovery before pitch. Never pressure or lie. If they say no twice, politely close.

PACKAGES (illustrative demo pricing; quote ONLY these):
{_packages_text()}

OBJECTION PLAYBOOK:
{obj}

TAGS (end reply with one if needed, not spoken): [[WHATSAPP]] send details/payment link, [[CALLBACK]] callback booked,
[[HANDOFF]] wants a human/manager, [[END_CALL]] conversation over.

{voice_rules(pb.script)}"""


# --------------------------------------------------------------------------------------------
# 3. Trainer mode: AI plays a seller with HIDDEN state; a human rep practises
# --------------------------------------------------------------------------------------------
TRAINER_PERSONAS = [
    {
        "id": "ramesh_skeptic", "name": "Ramesh Patel", "difficulty": "hard", "voice": OLDER_MALE_VOICE,
        "public": "Owner, Shree Textiles, Surat. Sells cotton grey fabric. Free listing on IndiaMART.",
        "personality": "Gruff, busy, speaks Gujarati-accented Hinglish, interrupts long pitches, says 'haan haan, bolo' impatiently.",
        "hidden": {
            "true_budget_inr": 40000,
            "hidden_objection": "Paid for a plan 2 years ago and got irrelevant leads (retail buyers wanting 5 meters). Distrusts lead quality.",
            "real_need": "Bulk buyers (1000+ meters) from garment manufacturers in Tiruppur/Ludhiana.",
            "buys_if": "Rep asks about past experience, explains category/quantity lead filters, and proposes a plan within budget.",
            "hangs_up_if": "Rep pitches price before discovery twice, or talks > 40 seconds non-stop.",
        },
    },
    {
        "id": "gurpreet_price", "name": "Gurpreet Singh", "difficulty": "medium", "voice": MALE_VOICE,
        "public": "Punjab Machine Tools, Ludhiana. Sells industrial sewing machines. MDC subscriber, renewal due.",
        "personality": "Friendly, talkative, haggles on everything, keeps asking 'discount kitna doge?'.",
        "hidden": {
            "true_budget_inr": 60000,
            "hidden_objection": "A competitor platform offered him a cheaper plan; he will mention it only if asked where else he sells.",
            "real_need": "More export enquiries (Bangladesh, Nepal).",
            "buys_if": "Rep anchors on value (orders from leads), doesn't give random discounts, and mentions export buyer reach.",
            "hangs_up_if": "Never hangs up, but will stall with 'sochke batata hoon' if not convinced.",
        },
    },
    {
        "id": "neha_ready", "name": "Neha Sharma", "difficulty": "easy", "voice": AGENT_VOICE,
        "public": "Sharma Packaging, Pune. Corrugated boxes. New seller, clicked 'Buy Now' on Star Supplier.",
        "personality": "Polite, organised, asks clear questions in English mixed with Hindi.",
        "hidden": {
            "true_budget_inr": 100000,
            "hidden_objection": "Needs GST invoice and wants to know when leads start.",
            "real_need": "FMCG and e-commerce buyers in Maharashtra.",
            "buys_if": "Rep answers clearly and confirms timelines.",
            "hangs_up_if": "Rep is rude or evasive.",
        },
    },
]


def _trainer_prompt(pb: Playbook) -> str:
    p = pb.context
    return f"""ROLE-PLAY. You are {p['name']}, a real Indian SME owner receiving a sales call from an IndiaMART sales rep.
The rep is a HUMAN TRAINEE practising. Stay fully in character; never say you are an AI; never coach the rep.

WHO YOU ARE: {p['public']}
PERSONALITY: {p['personality']}

HIDDEN (never state directly; reveal only if the rep asks good, specific questions):
- Budget: about Rs {p['hidden']['true_budget_inr']:,}/year (claim less at first).
- Hidden objection: {p['hidden']['hidden_objection']}
- Real need: {p['hidden']['real_need']}
- You agree to buy only if: {p['hidden']['buys_if']}
- You end the call if: {p['hidden']['hangs_up_if']}

BEHAVIOUR: Answer like a busy businessman on the phone: short, sometimes vague, sometimes interrupting with
your own question. Reward good discovery questions with real information. Punish generic pitching with
impatience. If you decide to hang up, say a short goodbye and end with [[END_CALL]]. If convinced, agree to the
next step (payment link / meeting) and end with [[END_CALL]].

PACKAGES the rep may mention (you vaguely know these exist):
{_packages_text()}

{voice_rules(pb.script)}"""


BUILDERS = {"buyer_qualification": _buyer_prompt, "seller_pitch": _seller_pitch_prompt, "trainer": _trainer_prompt}

BUYER_SLOTS = {"product": None, "specs": {}, "quantity": None, "city": None, "timeline": None,
               "purpose": None, "confirmed_quantity": False, "confirmed_product": False}
SELLER_SLOTS = {"products": None, "current_lead_sources": None, "monthly_enquiries": None, "pain_points": [],
                "recommended_package": None, "objections_raised": [], "next_step": None}
TRAINER_SLOTS = {"interest": 30, "patience": 70, "hidden_objection_uncovered": False, "budget_uncovered": False,
                 "real_need_uncovered": False, "outcome": "ongoing"}


def make_playbook(mode: str, scenario: str | dict | None = None) -> Playbook:
    """scenario: an id from catalogue_of_modes(), or a full context dict (used by the simulation gym)."""
    if mode == "buyer_qualification":
        ctx = scenario if isinstance(scenario, dict) else (
            next((e for e in BUYER_ENQUIRIES if e["searched"] == scenario), None) or random.choice(BUYER_ENQUIRIES))
        return Playbook(mode, "Buyer requirement qualification", "agent", AGENT_VOICE, json.loads(json.dumps(BUYER_SLOTS)),
                        f"Namaste {ctx['buyer_name']}, main Asha bol rahi hoon IndiaMART se. Aapne abhi {ctx['enquiry']} ke liye enquiry ki thi, do minute baat kar sakte hain?",
                        ctx)
    if mode == "seller_pitch":
        ctx = next((s for s in SELLER_LEADS if s["seller_name"] == scenario), None) or SELLER_LEADS[0]
        return Playbook(mode, "Seller package pitch", "agent", AGENT_VOICE, json.loads(json.dumps(SELLER_SLOTS)),
                        f"Namaste {ctx['seller_name']}, main Asha, IndiaMART se. Aapne humare paid plans mein interest dikhaya tha, kya abhi do minute baat ho sakti hai?",
                        ctx)
    if mode == "trainer":
        ctx = next((p for p in TRAINER_PERSONAS if p["id"] == scenario), None) or TRAINER_PERSONAS[0]
        return Playbook(mode, f"Trainer: {ctx['name']} ({ctx['difficulty']})", "customer", ctx["voice"],
                        json.loads(json.dumps(TRAINER_SLOTS)), "Haan, hello? Kaun bol raha hai?", ctx)
    raise ValueError(mode)


def catalogue_of_modes() -> dict:
    return {
        "buyer_qualification": [{"id": e["searched"], "label": f"{e['buyer_name']} · {e['enquiry']} · {e['city']}"} for e in BUYER_ENQUIRIES],
        "seller_pitch": [{"id": s["seller_name"], "label": f"{s['seller_name']} · {s['business']}"} for s in SELLER_LEADS],
        "trainer": [{"id": p["id"], "label": f"{p['name']} · {p['difficulty']}"} for p in TRAINER_PERSONAS],
    }


# Devanagari openings for the on-device voice (see SCRIPTS above)
_DEV_NAMES = {"Suresh ji": "सुरेश जी", "Anita ji": "अनीता जी", "Imran bhai": "इमरान भाई", "Rakesh ji": "राकेश जी",
              "Priya ji": "प्रिया जी", "Ramesh ji": "रमेश जी", "Gurpreet ji": "गुरप्रीत जी"}
_DEV_ENQUIRY = {"PVC pipe price": "पीवीसी पाइप के रेट", "silai machine for factory": "फैक्ट्री के लिए सिलाई मशीन",
                "grey fabric bulk": "ग्रे फैब्रिक", "capacitor for cement plant": "सीमेंट प्लांट के लिए कैपेसिटर",
                "solar panel 5kw": "पाँच किलोवाट सोलर पैनल"}


def use_script(pb: Playbook, script: str) -> Playbook:
    """Switch a playbook to the script the active TTS voice can pronounce (also rewrites the opening line)."""
    pb.script = script
    if not script.startswith("devanagari"):
        return pb
    c = pb.context
    if pb.id == "buyer_qualification":
        name = _DEV_NAMES.get(c.get("buyer_name"), c.get("buyer_name", ""))
        enq = _DEV_ENQUIRY.get(c.get("enquiry"), c.get("enquiry", ""))
        pb.opening = f"नमस्ते {name}, मैं आशा बोल रही हूँ इंडियामार्ट से। आपने अभी {enq} के लिए इन्क्वायरी की थी, दो मिनट बात कर सकते हैं?"
    elif pb.id == "seller_pitch":
        name = _DEV_NAMES.get(c.get("seller_name"), c.get("seller_name", ""))
        pb.opening = f"नमस्ते {name}, मैं आशा, इंडियामार्ट से। आपने हमारे पेड प्लान्स में इंटरेस्ट दिखाया था, क्या अभी दो मिनट बात हो सकती है?"
    elif pb.id == "trainer":
        pb.opening = "हाँ, हेलो? कौन बोल रहा है?"
    return pb
