"""Rules a supplier persona must never break. One rule set, three uses (INDUSTRY_DESIGN P5): it filters the
persona training data (training/persona/build_data.py), scores simulated calls, and guards every live persona
reply before it is spoken (app/pipeline/session.py)."""
from __future__ import annotations

import re

TAG = re.compile(r"\[\[([A-Z_]+)\]\]")
DEV = re.compile(r"[ऀ-ॿ]")
LAT = re.compile(r"[A-Za-z]")
AI_LEAK = re.compile(r"\b(AI|A\.I\.|language model|assistant|chatbot)\b|एआई|असिस्टेंट|भाषा मॉडल|ट्रेनिंग कॉल", re.I)
COACH = re.compile(r"(आपको|aapko)\s+(पहले|pehle|ऐसे|aise).{0,30}(चाहिए था|chahiye tha)|feedback|फीडबैक|सलाह देता|tip\b",
                   re.I)
PROPOSE = re.compile(r"(कल|परसों|आज शाम|kal|parson)\s.{0,20}(बजे|baje)|मीटिंग (कर लेते|रख लेते|फिक्स)|आ जाइए|aa jaiye", re.I)
# the supplier asking the BUYER-AGENT's questions (a mixed agent+persona fine-tune slipped into the agent role)
ROLE_SWAP = re.compile(r"(कितने|कितना|कितनी).{0,30}चाहिए.{0,30}(किलो|पीस|मीटर|टन)|किलो में या पीस में|पीस में या किलो में|"
                       r"डिलीवरी किस शहर|मैं आशा|इंडियामार्ट से बोल रही", re.I)
TRAINEE_ASKED_MEETING = re.compile(r"meeting|मीटिंग|milte|मिल|baje|बजे|time|टाइम|visit|call kar", re.I)

# what to tell the model when it breaks a rule live (it regenerates once with this private hint)
LIVE_FIX = {
    "ai_leak": "Stay in character: you are the supplier, a real business owner. Never mention AI, assistants or training.",
    "coaching": "You are the supplier, not a trainer. Never advise the caller how to sell; just react as the supplier.",
    "proposes_meeting": "Do not suggest a meeting or a time yourself. The caller has to ask for it.",
    "role_swap": "You are the SUPPLIER being called, not the caller. Never ask what quantity or product they need; "
                 "react to the rep's pitch as the supplier, in your own words.",
}


def persona_violations(reply: str, turn_idx: int, trainee_so_far: str) -> list[str]:
    v = []
    words = TAG.sub("", reply).split()
    if len(words) > 30:
        v.append("long")
    letters = len(DEV.findall(reply)) + len(LAT.findall(reply))
    if letters and len(DEV.findall(reply)) / letters < 0.5:
        v.append("script")                       # offline voice (Kokoro) needs Devanagari
    if AI_LEAK.search(reply):
        v.append("ai_leak")
    if ROLE_SWAP.search(reply):
        v.append("role_swap")
    if COACH.search(reply):
        v.append("coaching")
    if PROPOSE.search(reply) and not TRAINEE_ASKED_MEETING.search(trainee_so_far):
        v.append("proposes_meeting")
    tags = TAG.findall(reply)
    if "MEETING_BOOKED" in tags and turn_idx < 2:
        v.append("early_agree")
    if tags and tags[0] != "MEETING_BOOKED" and TAG.sub("", reply).strip().endswith("?"):
        v.append("tag_on_question")
    return v


def live_violation(phrase: str, trainee_so_far: str) -> str | None:
    """The first rule a phrase about to be spoken breaks, among those a regeneration can fix. Length is capped
    and tags are handled elsewhere in the live path."""
    for v in persona_violations(phrase, 99, trainee_so_far):
        if v in LIVE_FIX:
            return v
    return None
