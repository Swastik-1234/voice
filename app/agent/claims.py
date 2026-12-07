"""Approved claims: the only benefits the seller agent may state, and a detector for promises nobody approved.

Every claim is traced to one line of BASIC_MONTHLY_PLAN (app/agent/knowledge.py); nothing here adds a fact. (That plan
is itself marked "assumed" for the demo: when IndiaMART supplies the real plan sheet, edit BASIC_MONTHLY_PLAN and these
claims together.) The pitch step picks ONE claim matched to the seller's own problem; the live output guard drops any
seller sentence that promises an outcome, a lead count, a price or a percentage the approved claims do not cover.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

# id, what may be said (Hinglish, Roman script like the agent's replies), the plan line it comes from, and the words in
# the seller's answers that make it the most relevant claim
APPROVED_CLAIMS = [
    {"id": "buyleads", "source": "about 30 BuyLeads a month: fresh buyer requirements you can contact directly",
     "text": "Basic plan mein har mahine lagbhag 30 BuyLeads milti hain, yaani naye buyers ki requirement jinse aap seedha baat kar sakte hain.",
     "fits": ["kam enquiry", "कम इन्क्वायरी", "enquiry nahi", "इन्क्वायरी नहीं", "naye", "नए", "buyer nahi", "बायर नहीं",
              "purane", "पुराने", "referral", "reference", "रेफरेंस", "pehchan", "पहचान", "kam", "कम", "few"]},
    {"id": "ranking", "source": "listed ABOVE free sellers in category and city search",
     "text": "Basic plan mein aapki listing category aur city search mein free sellers se upar dikhti hai.",
     "fits": ["dikhte nahi", "दिखते नहीं", "search", "सर्च", "visibility", "listing", "लिस्टिंग", "free listing", "competition",
              "कॉम्पिटिशन", "competitor"]},
    {"id": "alerts", "source": "instant enquiry alerts on the IndiaMART app and WhatsApp",
     "text": "Nayi enquiry aate hi IndiaMART app aur WhatsApp par turant alert aata hai, taaki aap sabse pehle reply kar sakein.",
     "fits": ["late", "लेट", "miss", "मिस", "der", "देर", "reply", "रिप्लाई", "jawab", "जवाब", "time nahi", "टाइम नहीं"]},
    {"id": "verified", "source": "'Verified Supplier' badge after a GST and document check",
     "text": "GST aur documents check hone ke baad aapko 'Verified Supplier' badge milta hai, jo buyers ko aapki listing par dikhta hai.",
     "fits": ["bharosa", "भरोसा", "trust", "ट्रस्ट", "fake", "फेक", "fraud", "फ्रॉड", "verify", "वेरिफाई", "naya business", "नया"]},
    {"id": "catalogue", "source": "catalogue of up to 50 products with photos and prices",
     "text": "Aap 50 products tak photo aur price ke saath apna catalogue bana sakte hain.",
     "fits": ["products", "प्रोडक्ट्स", "variety", "वैरायटी", "range", "रेंज", "photo", "फोटो", "catalogue", "कैटलॉग"]},
    {"id": "filters", "source": "BuyLead preferences by category, city/state and minimum order quantity",
     "text": "BuyLeads ko category, shehar aur minimum order quantity se filter kar sakte hain, taaki aapki pasand ki quantity aur shehar ki leads aayein.",
     "fits": ["मोलभाव", "molbhav", "bargain", "negotiation", "rate", "रेट", "chhote", "छोटे", "small", "quantity", "क्वांटिटी",
              "bekar", "बेकार", "bad leads", "useless", "faltu", "फालतू", "door", "दूर", "shehar", "शहर"]},
]
CLAIMS = {c["id"]: c for c in APPROVED_CLAIMS}
DEFAULT_CLAIM = "buyleads"

# numbers the plan sheet itself states: price 2,999 / month, 18% GST, ~30 BuyLeads a month, 50 products, 3-month minimum,
# Rs 100 per BuyLead (objection playbook), 20-minute meeting
ALLOWED_NUMBERS = {2999.0, 18.0, 30.0, 50.0, 3.0, 100.0, 20.0}
LEADS_PER_MONTH = {30.0}                             # the only count of leads/buyers the plan sheet states

# outcome promises nobody can verify ("kam molbhav", "pakka order", "sales double", "guaranteed")
_PROMISE = re.compile(
    r"(guarantee|गारंटी|पक्का\s*(ऑर्डर|order|बिक्री|sale|मिल)|pakka\s*(order|sale|mil)|ज़रूर\s*(मिलेंगे|बिकेगा|आएंगे)|zaroor\s*(milenge|bikega|aayenge)|"
    r"double|दोगुना|dugna|duguna|(ज़्यादा|ज्यादा|zyada|jyada|more)\s*(sales?|सेल|बिक्री|bikri|profit|मुनाफा|munafa|orders?|ऑर्डर)|"
    r"(sales?|बिक्री|bikri|profit|मुनाफा|munafa|business|बिज़नेस)\s*(badh|बढ़|बढ|increase|grow)|"
    r"(कम|kam|less)\s*(मोलभाव|molbhav|bargain|negotiation)|(मोलभाव|molbhav|negotiation)\s*(से\s*बच|se\s*bach|नहीं\s*होग|nahi\s*hog|kam)|"
    r"seedha\s*rate\s*maang|सीधा\s*रेट|100\s*%|सौ\s*प्रतिशत|risk[\s-]*free|रिस्क\s*फ्री)", re.I)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(%|percent|प्रतिशत|pratishat)", re.I)
_COUNT = re.compile(r"(\d[\d,]*)\s*(?:\+\s*)?(buy\s*leads?|बायलीड्स?|leads?|लीड्स?|enquir\w*|इन्क्वायरी|इंक्वायरी|buyers?|बायर्स?|orders?|ऑर्डर)",
                    re.I)


def pick_claim(problem: str | None, lead_source=None) -> dict:
    """The approved claim most relevant to what the seller said (their problem first, then where buyers come from)."""
    text = " ".join([str(problem or ""), " ".join(lead_source) if isinstance(lead_source, list) else str(lead_source or "")]).lower()
    best, score = CLAIMS[DEFAULT_CLAIM], 0
    for c in APPROVED_CLAIMS:
        s = sum(1 for k in c["fits"] if k.lower() in text)
        if s > score:
            best, score = c, s
    return best


def is_approved(sentence: str) -> bool:
    s = sentence.lower()
    return any(fuzz.partial_ratio(c["text"].lower(), s) >= 85 for c in APPROVED_CLAIMS)


def unapproved_promise(sentence: str) -> str | None:
    """Why this seller sentence must not be spoken, or None. A sentence that is (nearly) an approved claim passes."""
    if is_approved(sentence):
        return None
    m = _PROMISE.search(sentence)
    if m:
        return f"outcome promise '{m.group(0)}'"
    for m in _PERCENT.finditer(sentence):
        if float(m.group(1)) not in ALLOWED_NUMBERS:
            return f"percentage {m.group(0)}"
    for m in _COUNT.finditer(sentence):
        try:
            n = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if n not in LEADS_PER_MONTH:                 # leads / enquiries / buyers / orders: only the plan's ~30 a month
            return f"count '{m.group(0)}'"
    return None
