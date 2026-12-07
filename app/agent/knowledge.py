"""Domain knowledge: a mini product catalogue (stand-in for IndiaMART's Search API + category tree),
seller packages, and an objection-handling library.

NOTE: package names follow IndiaMART's public naming, but prices/lead counts here are
ILLUSTRATIVE demo values, not official pricing. The agent is instructed never to quote
anything that is not in this file.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz, process

CATALOG = [
    # name, category, aliases (Hinglish / Devanagari / common mishearings), qualifying specs to ask
    {"name": "PVC Pipe", "category": "Pipes & Fittings", "aliases": ["pvc pipe", "पीवीसी पाइप", "pvc paip", "plastic pipe"],
     "specs": ["diameter (inch/mm)", "pressure class (kg/cm2)", "length per piece", "brand preference"], "units": ["meter", "piece"]},
    {"name": "PPR Pipe", "category": "Pipes & Fittings", "aliases": ["ppr pipe", "पीपीआर पाइप", "ppr paip"],
     "specs": ["diameter (mm)", "PN rating", "hot/cold water use"], "units": ["meter", "piece"]},
    {"name": "MS Pipe", "category": "Steel & Metal", "aliases": ["ms pipe", "mild steel pipe", "एमएस पाइप", "iron pipe"],
     "specs": ["diameter", "thickness (mm)", "ERW/seamless"], "units": ["kg", "tonne", "meter"]},
    {"name": "SS Pipe", "category": "Steel & Metal", "aliases": ["ss pipe", "stainless steel pipe", "एसएस पाइप", "steel pipe 304"],
     "specs": ["grade (304/316)", "diameter", "thickness"], "units": ["kg", "meter"]},
    {"name": "TMT Bar", "category": "Construction Material", "aliases": ["tmt bar", "tmt saria", "sariya", "सरिया", "rod", "टीएमटी"],
     "specs": ["diameter (8/10/12/16 mm)", "grade (Fe500/Fe550)", "brand"], "units": ["kg", "tonne"]},
    {"name": "Cement", "category": "Construction Material", "aliases": ["cement", "सीमेंट", "siment", "opc", "ppc"],
     "specs": ["type (OPC 43/53, PPC)", "brand"], "units": ["bag", "tonne"]},
    {"name": "Capacitor", "category": "Electrical", "aliases": ["capacitor", "कैपेसिटर", "condenser", "capicitor"],
     "specs": ["capacitance (uF / kVAR)", "voltage", "use (motor/power factor correction)"], "units": ["piece"]},
    {"name": "Air Compressor", "category": "Industrial Machinery", "aliases": ["compressor", "air compressor", "कंप्रेसर", "kompressor"],
     "specs": ["HP", "tank capacity (litre)", "single/three phase", "reciprocating/screw"], "units": ["piece"]},
    {"name": "Industrial Sewing Machine", "category": "Industrial Machinery", "aliases": ["sewing machine", "silai machine", "सिलाई मशीन", "juki machine"],
     "specs": ["type (lockstitch/overlock/flatlock)", "motor (clutch/servo)", "brand"], "units": ["piece"]},
    {"name": "Electrical Wire", "category": "Electrical", "aliases": ["wire", "cable", "तार", "taar", "house wire"],
     "specs": ["size (sq mm)", "copper/aluminium", "FR/FRLS", "coil length"], "units": ["meter", "roll"]},
    {"name": "LED Panel Light", "category": "Electrical", "aliases": ["led panel", "panel light", "led light", "एलईडी"],
     "specs": ["wattage", "size", "colour temperature", "round/square"], "units": ["piece", "box"]},
    {"name": "Solar Panel", "category": "Solar", "aliases": ["solar panel", "solar plate", "सोलर पैनल", "solar"],
     "specs": ["wattage", "mono/poly/bifacial", "DCR/non-DCR", "brand"], "units": ["piece"]},
    {"name": "Cotton Fabric", "category": "Textiles", "aliases": ["cotton fabric", "kapda", "कपड़ा", "cotton cloth", "grey fabric"],
     "specs": ["GSM", "width", "dyed/printed/grey", "count"], "units": ["meter", "kg"]},
    {"name": "Corrugated Box", "category": "Packaging", "aliases": ["corrugated box", "carton box", "गत्ते का डिब्बा", "packaging box"],
     "specs": ["size (LxWxH)", "ply (3/5/7)", "printing"], "units": ["piece"]},
    {"name": "HDPE Bag", "category": "Packaging", "aliases": ["hdpe bag", "pp bag", "woven bag", "bori", "बोरी"],
     "specs": ["size", "GSM", "laminated/unlaminated", "printing"], "units": ["piece", "kg"]},
    {"name": "Basmati Rice", "category": "Agriculture & Food", "aliases": ["basmati", "rice", "chawal", "चावल", "बासमती"],
     "specs": ["variety (1121/1509/Pusa)", "sella/steam/raw", "packing size"], "units": ["kg", "quintal", "tonne"]},
    {"name": "Turmeric Powder", "category": "Agriculture & Food", "aliases": ["turmeric", "haldi", "हल्दी", "haldi powder"],
     "specs": ["curcumin %", "packing", "organic/regular"], "units": ["kg"]},
    {"name": "Office Chair", "category": "Furniture", "aliases": ["office chair", "chair", "kursi", "कुर्सी", "revolving chair"],
     "specs": ["type (mesh/leather/executive)", "armrest", "budget per piece"], "units": ["piece"]},
    {"name": "CCTV Camera", "category": "Security", "aliases": ["cctv", "camera", "सीसीटीवी", "security camera"],
     "specs": ["resolution (MP)", "IP/analog", "indoor/outdoor", "with DVR/NVR"], "units": ["piece", "set"]},
    {"name": "Diesel Generator", "category": "Power", "aliases": ["generator", "dg set", "genset", "जनरेटर"],
     "specs": ["kVA rating", "silent/open", "brand"], "units": ["piece"]},
]

# Pairs that ASR / buyers mix up. The agent must confirm explicitly when one of these is heard.
CONFUSABLE = [("PVC Pipe", "PPR Pipe"), ("Capacitor", "Air Compressor"), ("MS Pipe", "SS Pipe"),
              ("tonne", "kg"), ("Cotton Fabric", "Electrical Wire")]

SELLER_PACKAGES = [  # illustrative
    {"name": "Mini Dynamic Catalog (MDC)", "price_inr_per_year": 35000, "buyleads_per_week": 10,
     "highlights": ["own product catalogue page", "visible in search", "lead manager app"]},
    {"name": "TrustSEAL", "price_inr_per_year": 55000, "buyleads_per_week": 20,
     "highlights": ["verified-supplier badge", "higher buyer trust and response", "everything in MDC"]},
    {"name": "Star Supplier", "price_inr_per_year": 95000, "buyleads_per_week": 50,
     "highlights": ["priority listing in category", "star badge", "dedicated account manager"]},
    {"name": "Leading Supplier", "price_inr_per_year": 160000, "buyleads_per_week": 70,
     "highlights": ["top placement in city+category", "max BuyLeads", "premium support"]},
]

# ASSUMED details of the plan trainees pitch (the brief says to make plausible ones up and state them).
BASIC_MONTHLY_PLAN = {
    "name": "IndiaMART Basic Monthly (assumed)",
    "price": "Rs 2,999 per month + 18% GST, billed monthly; minimum 3 months, then cancel any month",
    "benefits": [
        "listed ABOVE free sellers in category and city search",
        "about 30 BuyLeads a month: fresh buyer requirements you can contact directly",
        "instant enquiry alerts on the IndiaMART app and WhatsApp",
        "'Verified Supplier' badge after a GST and document check",
        "catalogue of up to 50 products with photos and prices",
    ],
    "suits": "small manufacturers and traders getting fewer than 10 useful enquiries a month on a free listing",
    "not_for": "exporters needing global reach or sellers wanting top-of-page placement (higher annual plans)",
    "meeting": "a 20-minute visit or video call with the area sales manager to set up the catalogue and lead filters",
    "lead_filters": "BuyLead preferences by category, city/state and minimum order quantity",
}


def plan_text() -> str:
    p = BASIC_MONTHLY_PLAN
    return (f"{p['name']}: {p['price']}. Benefits: " + "; ".join(p["benefits"]) + f". Suits {p['suits']}. "
            f"Not for {p['not_for']}. Lead filters: {p['lead_filters']}. The next step is {p['meeting']}.")


OBJECTIONS = {
    "price_too_high": "Acknowledge, then reframe: Rs 2,999 a month is about Rs 100 per BuyLead; one converted order usually covers months of the plan. The price is fixed: never discount or invent a cheaper plan.",
    "bad_lead_quality_before": "Empathise, ask which category and what went wrong. Explain lead filtering by category/city/quantity and buyer verification; offer to set lead preferences together.",
    "no_time_busy": "Respect it: ask for a specific callback slot (day + time) and confirm it. Never push for more than 20 seconds.",
    "already_on_other_platform": "Don't attack competitors. Ask what results they get there; position IndiaMART as an additional channel with the largest B2B buyer base.",
    "need_to_think_discuss_partner": "Agree, summarise the 2 benefits that mattered to them, and book a follow-up with the decision maker.",
    "competitors_on_same_plan": "Agree honestly that other sellers can buy it too. The edge comes from how they use it: reply to "
                                "BuyLeads within minutes (first responder wins most deals), set filters so only bulk buyers come, "
                                "and a complete catalogue with photos and prices; offer to set those up in the meeting.",
    "send_details_on_whatsapp": "Agree to send on WhatsApp, but first ask one qualifying question so the follow-up is relevant.",
}


# Hindi-mode STT writes English trade words in Devanagari ("PVC पाइप"); mixed-script queries fuzzy-match badly
LOANWORDS = {"पाइप": "pipe", "मशीन": "machine", "पाउडर": "powder", "कैमरा": "camera", "कपैसिटर": "capacitor",
             "कैपेसिटर": "capacitor", "सीमेंट": "cement", "बार": "bar", "फैब्रिक": "fabric", "लाइट": "light",
             "पैनल": "panel", "चेयर": "chair", "राइस": "rice", "पीवीसी": "pvc", "पीपीआर": "ppr", "एसएस": "ss",
             "एमएस": "ms", "टीएमटी": "tmt", "सीसीटीवी": "cctv", "एलईडी": "led", "कॉटन": "cotton"}


def romanise_trade_words(text: str) -> str:
    return " ".join(LOANWORDS.get(w, w) for w in text.split())


def search_catalog(query: str, limit: int = 3) -> list[dict]:
    """Fuzzy search over names and aliases (the role IndiaMART's Search API plays for VANI)."""
    query = romanise_trade_words(query)
    choices = {}
    for item in CATALOG:
        for a in [item["name"].lower(), *item["aliases"]]:
            choices[a] = item
    hits = process.extract(query.lower(), list(choices), scorer=fuzz.WRatio, limit=limit * 3)
    seen, out = set(), []
    for alias, score, _ in hits:
        it = choices[alias]
        if it["name"] in seen:
            continue
        seen.add(it["name"])
        out.append({**it, "score": round(score)})
        if len(out) == limit:
            break
    return out


def confusable_with(product: str) -> str | None:
    for a, b in CONFUSABLE:
        if product == a:
            return b
        if product == b:
            return a
    return None


CITIES = ["Indore", "Ludhiana", "Surat", "Nagpur", "Pune", "Delhi", "Mumbai", "Ahmedabad", "Jaipur", "Kanpur",
          "Rajkot", "Coimbatore", "Tiruppur", "Kolkata", "Chennai", "Hyderabad", "Bengaluru", "Noida", "Lucknow",
          # 2026-12-07 live call: "उड़ीसा का रावरकेला" was not a city we knew, so the enquiry's Ludhiana stayed
          "Rourkela", "Bhubaneswar", "Cuttack", "Patna", "Ranchi", "Jamshedpur", "Raipur", "Bhopal", "Vadodara",
          "Nashik", "Gurugram", "Faridabad", "Ghaziabad", "Varanasi", "Amritsar", "Jalandhar", "Chandigarh",
          "Visakhapatnam", "Vijayawada", "Madurai", "Kochi", "Guwahati", "Meerut", "Bhiwandi"]


CITY_HI = {"इंदौर": "Indore", "लुधियाना": "Ludhiana", "सूरत": "Surat", "नागपुर": "Nagpur", "पुणे": "Pune",
           "दिल्ली": "Delhi", "मुंबई": "Mumbai", "अहमदाबाद": "Ahmedabad", "जयपुर": "Jaipur", "कानपुर": "Kanpur",
           "राजकोट": "Rajkot", "कोयंबटूर": "Coimbatore", "तिरुपुर": "Tiruppur", "कोलकाता": "Kolkata", "कलकत्ता": "Kolkata", "calcutta": "Kolkata", "चेन्नई": "Chennai",
           "हैदराबाद": "Hyderabad", "बेंगलुरु": "Bengaluru", "नोएडा": "Noida", "लखनऊ": "Lucknow",
           "राउरकेला": "Rourkela", "रावरकेला": "Rourkela", "राउरकेल्ला": "Rourkela", "raurkela": "Rourkela",
           "भुवनेश्वर": "Bhubaneswar", "कटक": "Cuttack", "पटना": "Patna", "रांची": "Ranchi", "जमशेदपुर": "Jamshedpur",
           "रायपुर": "Raipur", "भोपाल": "Bhopal", "वडोदरा": "Vadodara", "नासिक": "Nashik", "गुरुग्राम": "Gurugram",
           "गुड़गांव": "Gurugram", "gurgaon": "Gurugram", "फरीदाबाद": "Faridabad", "गाज़ियाबाद": "Ghaziabad",
           "गाजियाबाद": "Ghaziabad", "वाराणसी": "Varanasi", "बनारस": "Varanasi", "अमृतसर": "Amritsar",
           "जालंधर": "Jalandhar", "चंडीगढ़": "Chandigarh", "विशाखापत्तनम": "Visakhapatnam", "विजयवाड़ा": "Vijayawada",
           "मदुरै": "Madurai", "कोच्चि": "Kochi", "गुवाहाटी": "Guwahati", "मेरठ": "Meerut", "भिवंडी": "Bhiwandi"}


def _skeleton(word: str) -> str:
    """Consonant skeleton, script-aware: Indoor/Indore -> "ndr", इंदोर/इंदौर -> "दर". Vowels are what STT gets wrong
    in names; consonants survive. ("Dehai" -> "d" no longer passes for Delhi -> "dl", which plain fuzzy ratio
    accepted and then fed to the agent as the caller's city.)"""
    w = word.lower()
    if re.search(r"[\u0900-\u097F]", w):
        return re.sub(r"[\u0900-\u0914\u093A-\u094F\u0951-\u0957\u0962\u0963\u093C]", "", w)
    return re.sub(r"[aeiouyhw]", "", w)


def match_cities(text: str, extra: list[str] | None = None) -> list[tuple[str, str, int]]:
    """Every city named in the caller's words, in order -> [(city, word heard, word index)]. STT turns "Indore" into
    "Indoor" or "इंदोर", and splits names it does not know ("राउर किला" for राउरकेला): adjacent word pairs are
    tried too."""
    from rapidfuzz import fuzz
    names = {c.lower(): c for c in CITIES + [x for x in (extra or []) if x]}
    names.update(CITY_HI)
    words = re.findall(r"[\w\u0900-\u097F]+", text)

    def hit(w: str, pair: bool = False) -> str | None:
        if len(w) < 4:
            return None
        sk = _skeleton(w)
        deva = bool(re.search(r"[\u0900-\u097F]", w))
        need = (4 if pair else (2 if deva else 3))         # a joined pair must carry a long skeleton to count
        for key, city in names.items():
            # skeleton match needs 3+ consonants AND the same first letter: "apne"/"open" must not become Pune,
            # "अंदर" must not become Indore (swept over 1,761 simulated caller lines)
            if (w.lower() == key or fuzz.ratio(w.lower(), key) >= 90
                    or (len(sk) >= need and sk == _skeleton(key) and w.lower()[0] == key[0])):
                return city
        return None

    out, i = [], 0
    while i < len(words):
        c = hit(words[i])
        if c:
            out.append((c, words[i], i))
            i += 1
            continue
        if i + 1 < len(words) and re.search(r"[\u0900-\u097F]", words[i]):
            c = hit(words[i] + words[i + 1], pair=True)
            if c:
                out.append((c, f"{words[i]} {words[i + 1]}", i))
                i += 2
                continue
        i += 1
    return out


def match_city(text: str, extra: list[str] | None = None) -> tuple[str, str] | None:
    """The first city named -> (city, word heard)."""
    m = match_cities(text, extra)
    return (m[0][0], m[0][1]) if m else None


# English words buyers use inside Hindi sentences. With the STT in Hindi mode, unboosted English words get
# "Hindi-fied" ("Scheduled" -> "सुबोध", "दो meter" -> "दो minute"); boosting them fixed both on live audio.
TRADE_WORDS = ["meter", "scheduled", "unscheduled", "inch", "mm", "diameter", "resale", "factory", "delivery",
               "quotation", "GST", "sample", "brand", "dozen", "box", "kg", "WhatsApp"]


# Practice calls: the TRAINEE pitches in long English-heavy Hinglish. On 132 real code-switched clips, Hindi-mode STT kept
# 71% of English words in Roman vs 80% for multi; boosting the pitch vocabulary protects the words the scorecard needs.
PITCH_WORDS = ["IndiaMART", "BuyLeads", "BuyLead", "subscription", "plan", "monthly", "verified", "badge", "listing",
               "catalogue", "GST", "meeting", "visit", "video call", "enquiry", "enquiries", "filter", "minimum quantity",
               "TrustSEAL", "app", "WhatsApp", "discount", "manager", "free listing", "leads"]


def spec_words(product: str | None) -> list[str]:
    """Option words for one product's specs: 'diameter (inch/mm)' -> diameter, inch, mm."""
    item = next((c for c in CATALOG if product and c["name"].lower() == product.lower()), None)
    if not item:
        return []
    words = re.findall(r"[A-Za-z][A-Za-z0-9]+", " ".join(item["specs"] + item["units"]))
    return [w for w in words if w.lower() not in {"per", "of", "or", "and", "the", "preference"}]


def keyterms(extra: list[str] | None = None, product: str | None = None) -> list[str]:
    """Domain vocabulary pushed to the STT for keyword boosting (names on this call, this product's spec words,
    trade words, products, cities)."""
    # Generic words are NOT boosted: boosting "Pipe" made the STT hear "पीस" (piece) as "Pipe" 27/150 times.
    names = [c["name"] for c in CATALOG if "pipe" not in c["name"].lower()] + ["PVC", "PPR", "piece", "पीस"]
    terms = ((extra or []) + spec_words(product) + TRADE_WORDS + names
             + ["IndiaMART", "TrustSEAL", "BuyLead", "kilogram", "quintal", "tonne"] + CITIES)
    return list(dict.fromkeys(terms))[:50]
