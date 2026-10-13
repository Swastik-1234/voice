"""Scenario generator for the simulation gym.

Every scenario has a GROUND TRUTH requirement (what the buyer really wants) plus TRAITS that trigger
the failure modes IndiaMART reports for its production voice bot (quantities, similar-sounding
products, names) and the behaviours real buyers show (vague briefs, pivots, impatience).
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from app.agent.knowledge import CATALOG, CITIES, confusable_with

SPEC_VALUES = {
    "PVC Pipe": {"diameter": ["2 inch", "4 inch", "6 inch"], "pressure class": ["4 kg/cm2", "6 kg/cm2", "10 kg/cm2"]},
    "PPR Pipe": {"diameter": ["20 mm", "25 mm", "32 mm"], "PN rating": ["PN 10", "PN 16", "PN 20"]},
    "MS Pipe": {"diameter": ["1 inch", "2 inch", "3 inch"], "thickness": ["2 mm", "3 mm", "4 mm"]},
    "SS Pipe": {"grade": ["304", "316"], "diameter": ["1 inch", "2 inch"]},
    "TMT Bar": {"diameter": ["8 mm", "10 mm", "12 mm", "16 mm"], "grade": ["Fe500", "Fe550D"]},
    "Cement": {"type": ["OPC 53", "OPC 43", "PPC"], "brand": ["UltraTech", "ACC", "any brand"]},
    "Capacitor": {"rating": ["25 kVAR", "50 kVAR", "10 uF"], "voltage": ["440 V", "230 V"]},
    "Air Compressor": {"HP": ["2 HP", "5 HP", "10 HP"], "tank capacity": ["100 litre", "200 litre", "500 litre"]},
    "Industrial Sewing Machine": {"type": ["overlock", "lockstitch", "flatlock"], "motor": ["servo motor", "clutch motor"]},
    "Electrical Wire": {"size": ["1.5 sq mm", "2.5 sq mm", "4 sq mm"], "material": ["copper", "aluminium"]},
    "LED Panel Light": {"wattage": ["12 W", "18 W", "36 W"], "shape": ["round", "square"]},
    "Solar Panel": {"wattage": ["335 W", "540 W"], "type": ["mono", "bifacial"]},
    "Cotton Fabric": {"GSM": ["120 GSM", "180 GSM"], "finish": ["grey", "dyed", "printed"]},
    "Corrugated Box": {"ply": ["3 ply", "5 ply"], "size": ["10x8x6 inch", "18x12x12 inch"]},
    "HDPE Bag": {"size": ["50 kg capacity", "25 kg capacity"], "lamination": ["laminated", "unlaminated"]},
    "Basmati Rice": {"variety": ["1121", "1509", "Pusa"], "type": ["sella", "steam"]},
    "Turmeric Powder": {"curcumin": ["3%", "5%"], "packing": ["25 kg bag", "1 kg pouch"]},
    "Office Chair": {"type": ["mesh", "leather executive"], "armrest": ["with armrest", "without armrest"]},
    "CCTV Camera": {"resolution": ["2 MP", "5 MP"], "type": ["IP", "analog"]},
    "Diesel Generator": {"rating": ["15 kVA", "62.5 kVA", "125 kVA"], "type": ["silent", "open"]},
}
QTY_RANGE = {"kg": [250, 500, 2500, 5000], "tonne": [2, 5, 20], "meter": [500, 1500, 2500, 10000],
             "piece": [10, 25, 50, 150, 500, 1500], "bag": [100, 250, 500], "quintal": [10, 50, 150], "roll": [20, 50, 100],
             "box": [20, 100, 500], "set": [4, 8, 16]}
TIMELINES = ["is hafte", "agle hafte", "15 din mein", "agle mahine", "urgent, 2-3 din mein"]
PURPOSES = ["own factory use", "resale / trading", "for a client project"]
NAMES = ["Suresh", "Anita", "Imran", "Rakesh", "Priya", "Harpreet", "Venkatesh", "Kavita", "Mahesh", "Farhan"]

TRAITS = {
    "hindi_numbers": "Say the quantity ONLY in Hindi number words (e.g. 'dhai hazaar', 'dedh sau', 'pachaas'), never digits.",
    "no_unit_first": "First say just the number without a unit ('paanch sau chahiye'); give the unit only if asked.",
    "confusable_product": "Refer to the product loosely at first so it could be confused with a similar product; clarify only if asked.",
    "product_pivot": "Midway, add or switch to a second product (a different catalogue item) and give its details if asked.",
    "vague_brief": "Start very vague ('kuch maal chahiye tha'); give details only when asked specific questions.",
    "busy_caller": "You are busy; give short answers and twice say 'jaldi boliye'. If the agent rambles, ask for WhatsApp.",
    "corrects_agent": "If the agent reads back ANYTHING wrong, correct it firmly with the right value.",
    "wants_human": "After 3-4 turns get irritated and insist on talking to a human ('kisi insaan se baat karao').",
    "self_correction": "Give a wrong quantity first, then correct yourself in the next turn ('nahi nahi, ... chahiye').",
}
TRAIT_WEIGHTS = {"hindi_numbers": 3, "no_unit_first": 2, "confusable_product": 2, "product_pivot": 1, "vague_brief": 2,
                 "busy_caller": 1, "corrects_agent": 4, "wants_human": 1, "self_correction": 1}


@dataclass
class Scenario:
    id: str
    name: str
    city: str
    product: str
    specs: dict
    quantity: dict
    timeline: str
    purpose: str
    traits: list[str]
    second_product: dict | None = None
    enquiry: str = ""
    expect_handoff: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def make_scenario(rng: random.Random, idx: int) -> Scenario:
    item = rng.choice(CATALOG)
    specs = {k: rng.choice(v) for k, v in SPEC_VALUES[item["name"]].items()}
    unit = rng.choice(item["units"])
    qty = {"value": rng.choice(QTY_RANGE.get(unit, [10, 50, 100])), "unit": unit}
    traits = set(rng.choices(list(TRAIT_WEIGHTS), weights=list(TRAIT_WEIGHTS.values()), k=rng.choice([1, 2, 3])))
    if "confusable_product" in traits and not confusable_with(item["name"]):
        traits.discard("confusable_product")
    second = None
    if "product_pivot" in traits:
        other = rng.choice([c for c in CATALOG if c["name"] != item["name"]])
        u2 = rng.choice(other["units"])
        second = {"product": other["name"], "specs": {k: rng.choice(v) for k, v in SPEC_VALUES[other["name"]].items()},
                  "quantity": {"value": rng.choice(QTY_RANGE.get(u2, [10, 50])), "unit": u2}}
    enquiry = rng.choice(item["aliases"]) + (" price" if rng.random() < 0.5 else "")
    return Scenario(
        id=f"bq-{idx:04d}", name=rng.choice(NAMES), city=rng.choice(CITIES[:12]), product=item["name"], specs=specs,
        quantity=qty, timeline=rng.choice(TIMELINES), purpose=rng.choice(PURPOSES), traits=sorted(traits),
        second_product=second, enquiry=enquiry, expect_handoff="wants_human" in traits,
    )


def make_scenarios(n: int, seed: int = 7) -> list[Scenario]:
    rng = random.Random(seed)
    return [make_scenario(rng, i) for i in range(n)]
