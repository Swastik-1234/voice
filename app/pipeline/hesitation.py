"""How people hold the floor on a Hinglish phone call: hesitations, fillers, thinking phrases, trailing connectors.

Used two ways: (1) to GENERATE training data for the turn detector (training/turn/build_data.py) - mid-thought
fragments ending in these forms are labelled "holding", and complete thoughts that merely START with a filler are
labelled "done", so the model learns the difference instead of reacting to a word; (2) as the explainable fallback
when the trained model is missing. Lists cover Devanagari (Deepgram's Hindi output), Roman Hinglish and English.
"""
from __future__ import annotations

import re

# vocal hesitation sounds (how STT writes them)
SOUNDS = ["अ", "अं", "अ...", "अअ", "आं", "आ", "उम्म", "उम", "हम्म", "ह्म्म", "हं", "एं", "उह", "ऊं", "म्म",
          "um", "umm", "uh", "uhh", "hmm", "hm", "er", "erm", "aa", "aaa", "mm", "mmm", "ah"]
# discourse fillers people say while finding the next words
FILLERS = ["वो", "वो क्या है", "वो क्या है ना", "मतलब", "मतलब कि", "यानी", "यानि", "जैसे", "जैसे कि", "क्या है ना",
           "क्या कहते हैं", "क्या बोलते हैं", "क्या बोलूं", "कैसे बोलूं", "कैसे बताऊं", "देखिए", "देखो", "सुनिए", "सुनो",
           "बात ये है कि", "बात ऐसी है", "असल में", "दरअसल", "सच बोलूं तो", "एक्चुअली", "बेसिकली", "लाइक",
           "अब", "अब देखो", "तो", "तो वो", "हां तो", "अच्छा तो", "हां वो", "वैसे", "ऐसा है कि", "ऐसा है",
           "matlab", "yaani", "jaise", "jaise ki", "wo", "woh", "wo kya hai", "kya hai na", "kya kehte hain",
           "dekhiye", "dekho", "suniye", "baat ye hai", "asal mein", "darasal", "waise", "aisa hai ki",
           "like", "you know", "i mean", "basically", "actually", "so", "well", "kind of", "sort of", "let me see"]
# explicit "give me a moment" phrases: the caller is ASKING for time
HOLD_REQUESTS = ["एक मिनट", "एक मिनट रुकिए", "एक सेकंड", "एक सेकंड रुकिए", "रुकिए", "रुको", "ज़रा रुकिए", "जरा रुकिए",
                 "रुकिए ज़रा", "होल्ड कीजिए", "होल्ड करो", "सोचने दीजिए", "सोचने दो", "सोच रहा हूं", "सोच रहा हूँ",
                 "सोच रही हूं", "सोच रही हूँ", "याद करता हूं", "याद कर रहा हूं", "याद नहीं आ रहा", "बताता हूं", "बताता हूँ",
                 "बताती हूं", "बताती हूँ", "देखता हूं", "देख रहा हूं", "चेक करता हूं", "चेक कर रहा हूं", "पूछ के बताता हूं",
                 "बस एक मिनट", "दो मिनट", "ek minute", "ek second", "ek sec", "rukiye", "ruko", "zara rukiye",
                 "sochne do", "soch raha hoon", "yaad karta hoon", "batata hoon", "dekhta hoon", "check karta hoon",
                 "एक 2nd", "1 2nd", "एक sec", "1 sec", "एक second", "1 second", "एक minute", "1 minute", "एक min",
                 "2 minute", "दो सेकंड", "बस एक सेकंड", "ek 2nd", "1 min",
                 "hold on", "one minute", "one second", "one sec", "just a second", "wait", "let me think",
                 "let me check", "give me a moment"]
# words that, at the END of a fragment, mean the sentence continues
CONNECTORS = ["और", "या", "लेकिन", "पर", "मगर", "तो", "कि", "क्योंकि", "जो", "जब", "अगर", "ताकि", "फिर", "साथ में",
              "बल्कि", "वरना", "इसलिए", "जैसे", "aur", "ya", "lekin", "par", "magar", "toh", "to", "ki", "kyunki",
              "jo", "jab", "agar", "phir", "fir", "isliye", "and", "or", "but", "because", "if", "when", "then"]
# the subset that near-certainly continues when it is the LAST word (used as a safety net over the model)
TRAILING = ["और", "या", "लेकिन", "पर", "मगर", "कि", "क्योंकि", "ताकि", "बल्कि", "वरना", "इसलिए", "aur", "lekin", "magar",
            "kyunki", "isliye", "and", "but", "because", "or"]
POSTPOSITIONS = ["में", "के", "का", "की", "से", "को", "पर", "तक", "वाला", "वाली", "वाले", "के लिए", "के साथ",
                 "के बारे में", "जैसा", "जितना", "mein", "ke", "ka", "ki", "se", "ko", "tak", "wala", "wali",
                 "ke liye", "ke saath", "for", "with", "of", "about", "in", "the", "a"]
# hedged numbers that usually continue ("करीब पाँच सौ ..." -> unit or range follows)
APPROX = ["करीब", "लगभग", "तकरीबन", "के आसपास", "कम से कम", "ज़्यादा से ज़्यादा", "एक", "दो-तीन", "चार-पांच",
          "पांच-छह", "karib", "lagbhag", "takriban", "around", "approx", "approximately", "about", "roughly"]
# fragments that START a thought (a subject with no verb yet)
STARTERS = ["मुझे", "हमें", "हमारा", "हमारी", "मेरा", "मेरी", "मेरे", "हम", "मैं", "आप", "आपका", "ये", "यह", "वो",
            "हमारे यहां", "mujhe", "humein", "hamara", "mera", "main", "hum", "aap", "ye", "i", "we", "my", "our"]
# short closings: these END a turn even though they look like fillers
CLOSINGS = ["बस", "बस इतना ही", "इतना ही", "इतना ही था", "बस यही", "हो गया", "ठीक है", "हम्म ठीक है", "अच्छा ठीक है",
            "हां बस", "जी बस", "और कुछ नहीं", "कुछ नहीं", "हां जी", "जी हां", "बिल्कुल", "सही है", "हां सही है",
            "bas", "bas itna hi", "itna hi", "ho gaya", "theek hai", "aur kuch nahi", "that's it", "that's all", "ok",
            "ओके", "ओके जी", "ओके सर", "हां ओके", "ठीक", "ठीक है जी", "थैंक यू", "थैंक्यू", "धन्यवाद", "शुक्रिया", "बाय",
            "ओके बाय", "चलिए ठीक है", "हां ठीक है", "अच्छा", "अच्छा जी", "जी ठीक है", "okay", "thank you", "thanks", "bye"]

_norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[.,!?।…\-]+", " ", (t or "").lower())).strip()
_HOLD_RX = re.compile(r"(?<![\wऀ-ॿ])(" + "|".join(sorted(map(re.escape, (h.lower() for h in HOLD_REQUESTS)), key=len,
                                                           reverse=True)) + r")(?![\wऀ-ॿ])")


def ends_with(text: str, words: list[str]) -> str | None:
    t = _norm(text)
    for w in sorted((x.lower() for x in words), key=len, reverse=True):
        if t == w or t.endswith(" " + w):
            return w
    return None


def hold_signal(text: str) -> str | None:
    """Explainable fallback: "request" (asked for time), "thinking" (ends in a hesitation/filler/connector), or None."""
    t = _norm(text)
    if not t:
        return None
    if ends_with(t, CLOSINGS):
        return None
    if _HOLD_RX.search(t) and len(t.split()) <= 8:
        return "request"
    if ends_with(t, SOUNDS + FILLERS + CONNECTORS + POSTPOSITIONS + APPROX + STARTERS):
        return "thinking"
    return None
