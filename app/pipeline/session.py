"""CallSession - the orchestrator. One instance per live call.

        mic PCM ──► VAD (local, every 32 ms) ──► speech segments, barge-in trigger
            └─────► STT (streaming)        ──► partial / final transcripts
   turn loop (every 40 ms): enough silence for WHAT was said? ──► commit user turn
   reply task: hints ─► LLM stream ─► phrase chunker ─► TTS stream ─► speaker
                                                     (cancellable at any moment = barge-in)

States: LISTENING -> THINKING (LLM running, no audio yet) -> SPEAKING -> LISTENING
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import random
import re
import time
import uuid
from contextlib import aclosing

import numpy as np
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from app.agent import persona_rules
from app.agent import state as call_state
from app.agent.entities import extract_quantities
from app.agent.knowledge import PITCH_WORDS, keyterms, match_city
from app.analysis.compliance import redact_record
from app.agent.playbooks import CLOSING_CUES, Playbook, call_ending_tags, normalize_tags, use_script
from app.config import settings

from app.pipeline.recorder import Recorder
from app.pipeline.turn import hold_state, silence_budget_ms
from app.pipeline.vad import SileroVAD
from app.providers.base import LLM, TTS, STTStream, TranscriptEvent
from rapidfuzz import fuzz

log = logging.getLogger("session")

FRAME_MS = 32
TAG_RE = re.compile(r"\[\[([A-Z_]+)\]\]")
MARKDOWN = re.compile(r"[*_#`]+")          # never let TTS read "asterisk asterisk"
# guard against the model narrating instead of speaking ("The user confirmed...", "Note: ...")
NARRATION = re.compile(r"^\s*(the (user|caller|buyer|customer)\b|user:|assistant:|note:|\(|summary:)", re.I)
# Hard cap per reply (~8-10 s of speech). Prompts ask for 20 words, but the LLM still produced 20-38 s monologues
# on a live call ("रुको, रुको"); the cap is enforced here, after the sentence that crosses it.
MAX_REPLY_CHARS, MAX_REPLY_SENTENCES = 110, 3
# The caller wants to end the call: answer with one goodbye, never another pitch (a live call repeated the same
# WhatsApp message five times while the caller said "call cut kijiye").
# "speed badhaiye", "bahut dheere bol rahe ho", "aur tez": the caller controls our speaking rate (a live caller asked
# 3 times; the agent SAID "main jaldi batati hoon" but the voice speed never changed)
FASTER = re.compile(r"(speed|स्पीड)(\s+\S+){0,2}\s*(बढ़ा|badha|increase)|(speed|स्पीड|fast|फास्ट|तेज़|तेज)\s*(में|me|mein)?\s*(बोल|bol)|(धीरे|dheere|slow)\s*(बोल|bol)\s*(रहे|rahe|रही|rahi)|"
                    r"(तेज़|तेज|tez|fast)\s*(बोल|bol)|और\s*तेज़?|aur\s*tez", re.I)
# not "जल्दी बोलिए": "जल्दी बोलिए, टाइम नहीं है" means get to the point (the "rushed" mood: shorter reply and a
# temporary speed-up), not a permanent speed change (a live call stacked both and stayed near max pace)
SLOWER = re.compile(r"(धीरे|dheere|slow)\s*(बोलिए|बोलो|boliye|bolo|please)|(बहुत|bahut)\s*(तेज़|तेज|fast|tez)\s*(बोल|bol)", re.I)
# Abuse: one calm warning, then a polite end (the enterprise pattern; never argue, never mirror the language)
ABUSE = re.compile(r"(?<![\u0900-\u097F\w])(chutiya|chutiye|madarchod|bhenchod|bhosdi\w*|harami|kamina|kutt[ae]|"
                   r"चूतिया|मादरचोद|भेनचोद|भोसड़ी\w*|हरामी|कमीने?|कुत्त[ेा]|"
                   r"idiot|stupid|shut up|bloody|f+u+c+k\w*)(?![\u0900-\u097F\w])", re.I)
_SPEC_END = object()


def _hint_key(h: str) -> str:
    """Hints minus the CALL STATE line: the background tracker may refresh slots between draft and commit, which
    is not a reason to throw a correct draft away (first test: 3 drafts, 0 reused)."""
    return "\n".join(x for x in h.splitlines() if not x.startswith("CALL STATE"))


def _norm_text(s: str) -> str:
    return re.sub(r"[^\w\u0900-\u097F]+", " ", s.lower()).strip()


HANGUP = re.compile(r"(call|कॉल|फ़?ोन|phone)\s*(cut|कट|रख|disconnect)|रख\s*(दीजिए|दो|दीजिये|देता|दीजिएगा)|फ़?ोन\s*रखिए|(?<!ध्यान )(?<!ध्यान में )(?<![\u0900-\u097F])रखिए(?![\u0900-\u097F])|"
                    r"\bbye\b|(?<![\u0900-\u097F])बाय(?![\u0900-\u097F])|disconnect|(?<!ध्यान )(?<!ध्यान में )(?<![\u0900-\u097F])रखो(?![\u0900-\u097F])", re.I)
SELLER_ALLOWED_RUPEES = {2999.0, 100.0, 3539.0}         # plan price, ~per BuyLead, price incl. GST
SELLER_FORBIDDEN = re.compile(r"पेमेंट\s*(मिल|आ\s*गया|हो\s*गया)|payment\s*(received|mil)|एक्टिव\s*हो|activate|डिस्काउंट\s*(दे|मिल)|"
                              r"discount\s*(de|mil)|लिंक\s*भेज|link\s*bhej|कस्टम\s*(मिनी\s*)?प्लान|custom\s*plan", re.I)
# a sentence also ends where the model glued the next one on without a space ("500 piece?Theek hai", seen from
# gpt-oss): punctuation followed directly by a capital or Devanagari letter. Decimals ("2.5") are not affected.
PHRASE_END = re.compile(r"([.!?।]+[\"')]?(?:\s|(?=[A-Z\u0900-\u097F]))|[!?।]+[\"')]?(?=\d))|(,\s)")
BACKCHANNEL = {"haan", "haa", "ha", "ji", "hmm", "hm", "ok", "okay", "achha", "accha", "theek", "hai", "han",
               "हाँ", "हां", "जी", "हम्म", "ओके", "अच्छा", "ठीक", "है", "yes", "yeah", "right",
               "boliye", "bolo", "bataiye", "बोलिए", "बोलो", "बताइए",
               # Vapi's acknowledgementPhrases idea, in Hinglish: listening sounds never stop the agent
               "समझ", "गया", "गई", "सही", "बिल्कुल", "जी हां", "हाँ जी", "accha", "samjha", "samajh", "gaya", "sure",
               "got", "it", "i", "see", "mm", "mhmm", "uh-huh", "yeah", "हम्म्म", "अच्छा जी", "ठीक है"}
# Vapi's interruptionPhrases idea: these words mean "stop talking NOW", even alone and even quietly
INTERRUPT_WORDS = {"ruko", "रुको", "रुकिए", "rukiye", "wait", "stop", "hold", "ek", "एक", "minute", "मिनट", "second",
                   "सेकंड", "suniye", "सुनिए", "suno", "सुनो", "nahi", "नहीं", "nahin", "no", "लेकिन", "lekin", "but",
                   "par", "पर", "actually", "bas", "बस", "arre", "अरे", "matlab", "मतलब", "sorry", "excuse"}


def voice_script(tts) -> str:
    """Which script the LLM must write so the active voice pronounces it as Hindi:
    Cartesia -> Roman Hinglish; Sarvam Bulbul -> Devanagari + digits; Kokoro -> Devanagari + number words."""
    from app.providers.tts_local import LocalTTS
    if isinstance(tts, LocalTTS):
        return "devanagari"
    cloud = getattr(tts, "cloud", tts)
    if type(tts).__name__ == "FallbackTTS" and type(cloud).out_of_credit:
        return "devanagari"                       # will fall back to Kokoro
    if type(cloud).__name__ == "SarvamTTS":
        return "mixed" if settings.sarvam_tts_model.startswith("bulbul:v4") else "devanagari_digits"
    return "roman"




_UNIT_AFTER = r"\s*(?:kg|kilo|ton|tonne|piece|pieces|pcs|meter|metre|litre|liter|bag|box|quintal|set|roll|किलो|टन|पीस|मीटर|लीटर)"


# LLMs writing Devanagari drift into formal Hindi even when told not to. A phone agent saying "क्षमा कीजिए"
# sounds like a robot reading a notice; swap the usual offenders for what people actually say.
SPOKEN = [(re.compile(p), r) for p, r in [
    (r"क्षमा\s*(कीजिएगा|कीजिए|करें|चाहती हूँ|चाहती हूं)", "सॉरी"), (r"माफ़?\s*(कीजिएगा|कीजिए|करें)", "सॉरी"),
    (r"आवश्यकता", "ज़रूरत"), (r"कृपया", "प्लीज़"), (r"धन्यवाद", "थैंक यू"), (r"सूचित", "बता"),
    (r"प्राप्त", "मिल"), (r"उपलब्ध", "अवेलेबल"), (r"संपर्क", "कॉन्टैक्ट")]]


# "10-15 piece" was read so the caller heard only "दस" and corrected it four times (call 20261208-180050): say "10 से 15"
RANGE = re.compile(r"(?<![\d/.:-])(\d{1,4}(?:\.\d+)?)\s*[-–—]\s*(\d{1,4}(?:\.\d+)?)(?![\d/:-])")


def _range(m):      # only a real range (the second number is larger): never a phone, ID or date written with a dash
    return f"{m.group(1)} से {m.group(2)}" if float(m.group(2)) > float(m.group(1)) else m.group(0)


def spoken_hindi(text: str) -> str:
    for p, r in SPOKEN:
        text = p.sub(r, text)
    return RANGE.sub(_range, text)


def _strip_false_currency(text: str) -> str:
    """The STT sometimes formats a spoken quantity as money ("4,500 piece" -> "₹4,500 piece"). A number
    followed by a unit is a quantity, never a price: drop the rupee sign there."""
    return re.sub(r"₹\s?([\d,\.]+)(?=" + _UNIT_AFTER + ")", r"\1", text, flags=re.I)


# Instant acknowledgements ("latency masking"): humans answer within ~300 ms, an LLM+TTS reply takes ~1.5 s.
# A short pre-synthesised filler in the agent's own voice fills that gap the moment the caller's turn ends.
# hold-the-floor nudges, by who the AI is and why the caller paused (never the same one twice in a row)
NUDGES = {
    ("agent", "thinking"): ["जी, बोलिए…", "हम्म, जी?", "जी, मैं सुन रही हूँ।", "जी, आराम से बताइए।"],
    ("agent", "request"): ["जी, आराम से।", "जी, कोई बात नहीं, मैं लाइन पर हूँ।", "जी, ज़रूर।"],
    ("customer", "thinking"): ["हाँ, बोलो…", "हम्म?", "हाँ, आगे?"],
    ("customer", "request"): ["हाँ, ठीक है।", "हाँ बोलो, आराम से।"],
}
FILLERS = {"agent": ["जी,", "हम्म,", "अच्छा,"], "customer": ["हाँ,", "अच्छा,", "हम्म,"]}
TAG_LINES = {   # what to SAY when a reply is only a hidden tag
    ("agent", "HANDOFF"): "जी, बिल्कुल। मैं अभी अपने सहयोगी से आपकी बात करवाती हूँ, वो जल्दी ही आपको कॉल करेंगे।",
    ("agent", "WHATSAPP"): "जी, मैं सारी जानकारी आपको व्हाट्सएप पर भेज देती हूँ।",
    ("agent", "END_CALL"): "जी, समय देने के लिए धन्यवाद। नमस्ते।",
    ("customer", "END_CALL"): "ठीक है, बाद में बात करते हैं।",
    ("customer", "FOLLOW_UP"): "ठीक है, बाद में फ़ोन करना।",
    ("customer", "MEETING_BOOKED"): "ठीक है, मिलते हैं।",
}
LATENCY_GUARD_S = 0.6     # commit -> no reply audio yet -> play an acknowledgement so the caller never hears dead air
                          # (was 1.2 s while an eager filler played before every commit; that filler now waits
                          # when a draft is running, so the guard has to catch slow replies sooner)
REPEAT_ASKED = re.compile(r"(repeat|रिपीट|फिर से|दोबारा|एक बार और|फिरसे|बता दीजिए|बताइए ना|confirm|कन्फर्म|"
                          r"(?<![\u0900-\u097F])ना\s*\?|^\s*(नहीं|नही|no)\b)", re.I)
REPEAT_HINT = ("\nYou were about to repeat what you JUST said. Say something different that moves the conversation "
               "(react to what they said, or a new point), in a few words.")
# leftovers of a hidden [[TAG]] the model split or mangled ("…बीते। ]]" was spoken in a live call): brackets never
# belong in speech, so strip any fragment before TTS
STRAY_TAG = re.compile(r"\[\[?[A-Z_]{2,}\]?\]?|[A-Z_]{3,}\]\]|[\[\]]+")
ACK_LEAD = re.compile(r"^\s*(जी हाँ|जी|अच्छा|ठीक है|समझ गई|समझ गया|हाँ|हम्म|ji|jee|achha|accha|theek hai|thik hai|samajh gayi|haan|hmm)"
                      r"(?=[\s,।.!?]|$)\s*[,।.!]?\s*", re.I)        # word boundary: never cut "जीएसटी"


class PrefetchedVoice:
    """The first phrase of a DRAFTED reply, synthesised while the caller is still silent: its audio is buffered and
    released the moment the turn is committed (if the reply really starts with exactly this phrase). Takes the model's
    first words and the voice's first-audio time (~300 + ~500 ms on Sarvam) off the critical path of a drafted turn.
    Wraps the voice stream: audio() replays what was buffered, then follows the live stream; text goes straight on."""

    def __init__(self, stream, text: str, pace: float | None = None):
        self.stream, self.text, self.pace = stream, text, pace
        self.chunks: list[bytes] = []
        self.done, self.failed = False, False
        self.first_push: float | None = None
        self._more = asyncio.Event()
        self._reader = asyncio.create_task(self._read())

    async def _read(self):
        try:
            async for c in self.stream.audio():
                self.chunks.append(c)
                self._more.set()
        except asyncio.CancelledError:
            raise
        except Exception:
            self.failed = True
        finally:
            self.done = True
            self._more.set()

    def ready_ms(self) -> int:
        return sum(len(c) for c in self.chunks) // 2 * 1000 // max(1, settings.tts_sample_rate)

    async def audio(self):
        i = 0
        while True:
            while i < len(self.chunks):
                i += 1
                yield self.chunks[i - 1]
            if self.done:
                return
            self._more.clear()
            if i < len(self.chunks):
                continue
            await self._more.wait()

    async def push_text(self, text: str):
        await self.stream.push_text(text)

    async def end_text(self):
        await self.stream.end_text()

    async def cancel(self):
        self._reader.cancel()
        try:
            await self.stream.cancel()
        except Exception:
            pass


def phrase_end(buf: str, min_comma: int):
    """The first place a phrase may end: a sentence end, or a comma at least `min_comma` chars in. (The reply loop
    used to take the LEFTMOST boundary and, when that was a too-early comma ("जी, …"), wait for more text, which never
    moves the leftmost boundary: on Bulbul a reply opening "जी, …" was spoken only once the model had finished it all.)"""
    for mt in PHRASE_END.finditer(buf):
        if not (mt.group(2) and mt.end() < min_comma):
            return mt
    return None


def first_phrase(text: str, sentence_only: bool) -> str | None:
    """The phrase the reply loop will push FIRST, predicted from a draft's text so far (None: not settled yet). Mirrors
    _reply's first-push rules (tags dropped, an early comma piece needs 8+ chars on Bulbul, a comma piece whose core is
    under 12 chars is held and merged with the next one). Only a prediction: the audio is used only if the reply's
    actual first phrase is identical."""
    buf = TAG_RE.sub("", normalize_tags(text))
    if "[[" in buf:
        return None
    held = ""
    while True:
        mt = phrase_end(buf, 8 if sentence_only else 2)
        if not mt:
            return None
        phrase, buf = buf[: mt.end()], buf[mt.end():]
        if NARRATION.match(phrase):
            return None
        phrase = STRAY_TAG.sub("", MARKDOWN.sub("", phrase))
        probe = held + phrase
        m_lead = ACK_LEAD.match(probe)
        core = probe[m_lead.end():] if m_lead else probe
        if mt.group(2) and len(_norm_text(core)) < 12:
            held = probe
            continue
        return spoken_hindi(probe) if sentence_only else probe


@dataclass
class TurnMetrics:
    turn: int
    endpoint_ms: float = 0          # last voice -> we decided the turn ended
    llm_ttft_ms: float = 0          # turn commit -> first LLM token
    tts_ttfb_ms: float = 0          # first text sent to TTS -> first audio byte
    voice_to_voice_ms: float = 0    # caller stops speaking -> agent audio starts (what humans feel)
    interrupted: bool = False
    ack_ms: float = 0               # caller stops -> instant acknowledgement starts (0 = none played)
    overlap: bool = False           # caller spoke during the agent's turn; excluded from latency stats
    speculative: bool = False       # the reply was already being generated before the turn was committed
    ftr_ms: float | None = None     # Finalize sent -> final transcript (SquadStack's "FTR" latency)
    warm_voice: bool = False        # the reply used the TTS socket opened while the caller was talking
    client_v2v_ms: float | None = None   # caller stops -> reply AUDIBLE at the caller (client playout report, RTT-corrected)
    # per-stage trace (ms after the caller's last voice): where the time of this turn went
    stt_final_ms: float | None = None   # the STT's final transcript arrived (0 = it was already in hand when the voice ended)
    draft_lead_ms: float | None = None  # the draft used for this reply started this long before the commit
    prefetched_ms: float | None = None  # the reply's first phrase was synthesised during the silence: audio already
                                        # buffered at the first push (ms of it)
    untranscribed_tail_ms: float | None = None   # voice after the last final that produced no words (breath, a trailing
                                                 # syllable, noise): why stt_final_ms used to come out negative
    commit_ms: float | None = None      # the turn was committed (LLM request sent)
    first_token_ms: float | None = None # first LLM token
    first_audio_ms: float | None = None # first reply audio sent to the client
    at_s: float | None = None           # when the caller's last voice of this turn ended (seconds into the call)
    model: str | None = None            # which model actually produced this reply (the chain/hedge winner)


@dataclass
class TranscriptEntry:
    role: str          # "user" (human on the mic) | "assistant" (AI)
    text: str
    t_start: float
    t_end: float
    asr_confidence: float | None = None
    interrupted: bool = False
    words: list = field(default_factory=list)


# Mood in the voice (the guide's "emotional intelligence" step, with the one control Bulbul documents: pace).
# A supplier who is running out of patience talks faster and clipped; an engaged one relaxes; a confused first-timer
# speaks slowly. Offsets on top of the call's pace (which the caller can still change by asking).
ARCHETYPE_PACE = {"busy": 0.08, "angry": 0.06, "price": 0.0, "confused": -0.10, "curious": 0.02}
WARM_MAX_S = 30.0       # an idle Bulbul socket was still fine after 40 s


# Caller emotion -> how the AGENT speaks (buyer / seller calls). Instant cues from the caller's own words (the
# background tracker's sentiment lags a turn), checked in priority order. Each one changes the wording (a private
# style hint) and the voice (pace offset): de-escalate an annoyed caller slowly and calmly, simplify for a confused
# one, get to the point for a rushed one, match a warm one.
EMOTION_CUES = [
    ("annoyed", re.compile(r"फालतू|फ़ालतू|बकवास|परेशान|गुस्सा|दिमा[गग़]़? ?(?:खराब|ख़राब|मत खा)|बार[- ]?बार|कितनी बार|बेकार|झूठ|धोखा|तंग|irritat|annoy|"
                           r"faltu|bakwas|pareshan|gussa|baar baar|kitni baar|bekar|jhooth|fraud|मत करो|बंद करो|छोड़ो|chhodo", re.I)),
    ("confused", re.compile(r"समझ नहीं|समझा नहीं|समझी नहीं|क्या मतलब|मतलब क्या|मतलब\?|फिर से बता|दोबारा बता|कैसे काम|"
                            r"samajh nahi|samjha nahi|kya matlab|matlab kya|phir se bata|dobara|confus|"
                            r"नहीं पता|पता नहीं|मुझे नहीं मालूम", re.I)),
    ("rushed", re.compile(r"जल्दी|फटाफट|टाइम नहीं|समय नहीं|बिज़ी|बिजी|व्यस्त|सीधे|पॉइंट पर|शॉर्ट में|"
                          r"jaldi|fatafat|time nahi|busy|seedha|point pe|short mein|quickly", re.I)),
    ("warm", re.compile(r"बढ़िया|बहुत अच्छा|अच्छा लगा|शानदार|ज़रूर(?!त)|जरूर(?!त)|इंटरेस्टेड|दिलचस्प|धन्यवाद|शुक्रिया|"
                        r"badhiya|bahut accha|great|awesome|interested|zaroor|sounds good|thank", re.I)),
]
EMOTION_STYLE = {
    "annoyed": "\nCALLER MOOD: annoyed. Lower your energy: acknowledge it and apologise in a few words, stay calm, do NOT "
               "pitch in this reply; ask one gentle question or offer to call back.",
    "confused": "\nCALLER MOOD: confused. Slow down: say it again in simpler everyday words, one idea only, no jargon, "
                "then check they understood.",
    "rushed": "\nCALLER MOOD: in a hurry. One short sentence, straight to the point; offer to send details on WhatsApp.",
    "warm": "\nCALLER MOOD: positive. Match their warmth: friendly and a little more energetic, then move to the next step.",
}
EMOTION_PACE = {"annoyed": -0.10, "confused": -0.12, "rushed": 0.10, "warm": 0.04}
EMOTION_LABEL = {"annoyed": "calm, slower", "confused": "simpler, slower", "rushed": "brief, faster", "warm": "warmer, livelier"}


def caller_emotion(text: str, tracker_sentiment: str | None = None) -> str | None:
    for name, rx in EMOTION_CUES:
        if rx.search(text or ""):
            return name
    return {"angry": "annoyed", "negative": "annoyed", "positive": "warm"}.get((tracker_sentiment or "").lower())


def mood_pace(base: float, archetype: str | None, slots: dict) -> float:
    p = base + ARCHETYPE_PACE.get(archetype or "", 0.0)
    patience, interest = slots.get("patience"), slots.get("interest")
    if isinstance(patience, (int, float)) and patience < 35:
        p += 0.10
    if isinstance(interest, (int, float)) and interest >= 65:
        p -= 0.04
    return round(min(1.5, max(0.85, p)), 2)


def parse_experiment(spec: str) -> dict | None:
    """"pitch_pause:endpoint_silence_pitch_ms=500|700" -> {name, setting, values: {A, B}}; None if unset or malformed."""
    m = re.fullmatch(r"\s*([\w-]+):(\w+)=([^|]+)\|([^|]+)\s*", spec or "")
    if not m:
        return None
    return {"name": m.group(1), "setting": m.group(2), "values": {"A": m.group(3).strip(), "B": m.group(4).strip()}}


class CallSession:
    def __init__(self, pb: Playbook, stt_factory: Callable[..., STTStream], tts: TTS, llm: LLM,
                 send_json: Callable[[dict], Awaitable[None]], send_audio: Callable[[bytes], Awaitable[None]],
                 state_llm: LLM | None = None):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.pb, self.tts, self.llm = pb, tts, llm
        tt_fields = {f.name for f in dataclasses.fields(type(settings.tt))}
        self.tt = dataclasses.replace(settings.tt, **{k: v for k, v in pb.plan.items() if k in tt_fields})
        self.silence_timeout_s = pb.plan.get("silence_timeout_s", settings.silence_timeout_s)
        self.max_call_s = pb.plan.get("max_call_s", settings.max_call_s)
        self.speculate = settings.speculate
        self.prefetch_voice = settings.prefetch_voice
        self.caller_emotion: str | None = None      # agent calls: how the caller sounds now (drives style + pace)
        self.tracker_sentiment: str | None = None
        self.experiment = parse_experiment(settings.ab_experiment)
        if self.experiment:
            ex = self.experiment
            ex["arm"] = random.choice("AB")
            ex["value"] = ex["values"][ex["arm"]]
            if ex["setting"] in tt_fields:
                self.tt = dataclasses.replace(self.tt, **{ex["setting"]: type(getattr(self.tt, ex["setting"]))(ex["value"])})
            elif ex["setting"] == "silence_timeout_s":
                self.silence_timeout_s = float(ex["value"])
            elif ex["setting"] == "speculate":                   # early reply drafts on/off, measured live
                self.speculate = str(ex["value"]).strip().lower() in ("1", "true", "on")
            else:                                       # unknown setting: no fake A/B results
                log.warning("AB_EXPERIMENT setting %r is not a TurnTaking field or silence_timeout_s: ignored", ex["setting"])
                self.experiment = None
        # fingerprint of the behaviour config, stored on every call: lets live calls be compared by variant (A/B)
        self.config_variant = hashlib.sha1(json.dumps([dataclasses.asdict(self.tt), self.silence_timeout_s, self.max_call_s,
                                                       settings.talker, settings.tts_provider], sort_keys=True,
                                                      default=str).encode()).hexdigest()[:10]
        script = voice_script(tts)
        if script != "roman":
            use_script(pb, script)
        self.voice_needs_sentences = script in ("devanagari_digits", "mixed")      # Sarvam Bulbul (v3 / v4)
        self.state_llm = state_llm             # background tracker (None = disabled)
        if hasattr(llm, "on_fallback"):
            llm.on_fallback = lambda detail: self._event("llm_fallback", detail=detail)
        self.send_json, self.send_audio_out = send_json, send_audio
        ctx = pb.context
        self.stt = stt_factory(self._on_transcript, keyterms=keyterms(
            [v for v in (ctx.get("city"), ctx.get("buyer_name", "").replace(" ji", ""), ctx.get("seller_name", "").replace(" ji", ""),
                         ctx.get("name")) if v] + (PITCH_WORDS if pb.id == "trainer" else []),
            product=ctx.get("product") or ctx.get("searched")))
        self.vad = SileroVAD()
        self.rec = Recorder()

        self.state = "listening"
        self.t0 = time.monotonic()
        self.history: list[dict] = []
        self.transcript: list[TranscriptEntry] = []
        self.metrics: list[TurnMetrics] = []
        self.events: list[dict] = []
        self.user_segments: list[list[float]] = []     # VAD speech segments [start, end] (s)
        self.agent_segments: list[list[float]] = []    # agent audio played [start, end] (s)

        # user-turn buffer
        self.finals: list[str] = []
        self.final_confs: list[float] = []
        self.final_words: list[dict] = []
        self.interim = ""
        self.turn_start: float | None = None
        self.low_conf_streak = 0
        self.slot_snapshots: list[str] = []   # lead state after each caller turn: detects a call going in circles
        self.turn_held = False      # caller speech arrived while the agent was speaking
        self.last_text_change = 0.0  # call-time the caller's transcript last changed
        self.undo_used = False       # premature-endpoint undo allowed once per committed turn
        self.agent_text_now = ""     # what the agent is currently saying (for echo detection)
        # near-field gating: loudness of every 32 ms of mic audio, on the same clock as STT word timestamps
        self.frame_rms: list[float] = []
        self._rms_buf = np.zeros(0, np.float32)
        # caller's own loudness = median energy of words they spoke during THEIR turns (robust, unbiased:
        # learned from all confident words, not only from words that already passed the gate)
        self.level_samples: list[float] = []
        self.dropped_bg_words = 0
        self.prev_committed_until = 0.0
        self.committed_until = 0.0   # STT-clock time (s) of the last word already committed to a turn
        self.pending_word_end = 0.0  # end time of the newest word in the current (uncommitted) turn
        self.first_new_word: float | None = None   # STT-clock start of the first word after the last commit

        # voice activity
        self.in_speech = False
        self.speech_run_ms = 0
        self.silence_run_ms = 0
        self.last_voice = 0.0

        # current reply
        self.reply_task: asyncio.Task | None = None
        # two-stage barge-in: pause the agent's voice the moment the caller starts talking over it (VAD + loudness),
        # then either confirm with STT words (stop for good) or resume (cough, "hmm", background)
        self.paused_at: float | None = None
        self.false_pauses = 0                     # per reply; after 2 we stop soft-pausing (speakerphone echo)
        self.abuse_strikes = 0
        # speculative reply: start the LLM on stable words while the silence window is still running
        self.spec: dict | None = None
        self.silence_prompts = 0                    # Vapi-style call control: check in, then close, on silence
        self.spec_started = self.spec_hits = 0
        self.tts_stream = None
        # playout protocol: every spoken thing is a numbered segment inside an audio GENERATION. An interruption
        # starts a new generation; audio of an older one is never sent (the cancelled reply's last chunks used to be
        # able to slip out after "clear"), and the client drops anything that arrives tagged with an old one.
        self.gen = 0
        self.seg = 0
        self.seg_now: int | None = None              # segment of the reply being spoken
        self.playout: dict[int, dict] = {}           # seg -> what the client reported it actually played
        self.rtt_s: float | None = None              # client round trip (ping/pong)
        self.echo_rms: list[float] = []              # mic loudness while the agent speaks (its echo)
        self.vad_levels: list[float] = []            # caller loudness from VAD speech frames (before STT words exist)
        self._tick_now = asyncio.Event()
        self._pending_ftr: float | None = None        # Finalize -> final transcript time of the turn being committed
        self._pending_ack_ms = 0                      # when the acknowledgement for that turn started
        self._warm: dict | None = None                # TTS socket opened while the caller talks (next reply's voice)
        self._finalized_burst = False
        self.trace_finalize_t: float | None = None   # per-turn trace: when Finalize was sent / the final arrived
        self.trace_final_t: float | None = None
        self.play_start: float | None = None      # call-time (s) when current reply audio began
        self.play_end: float = 0.0                # call-time (s) when queued audio finishes playing
        self.pending_tags: list[str] = []
        self.ended = False
        self.fillers: dict[str, bytes] = {}          # filler text -> PCM, synthesised once per call
        self.nudges: dict[str, bytes] = {}           # hold-the-floor nudges ("जी, बोलिए…"), same voice
        self.hold_nudged, self.last_nudge = False, None
        self.last_filler: str | None = None
        self.filler_played: str | None = None
        # missed-answer rescue: VAD heard the caller but streaming STT produced no words
        self.rescue_seg = -1          # index of the last user segment we tried to rescue
        self.rescue_t = 0.0           # call-time we asked the stream to finalize it
        self.rescue_task: asyncio.Task | None = None
        self._turn_loop: asyncio.Task | None = None
        self._state_tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ helpers
    def now(self) -> float:
        return time.monotonic() - self.t0

    async def _set_state(self, s: str):
        if s != self.state:
            self.state = s
            await self.send_json({"type": "state", "state": s})

    async def _event(self, kind: str, **detail):
        e = {"t": round(self.now(), 2), "kind": kind, **detail}
        self.events.append(e)
        await self.send_json({"type": "event", **e})

    # ------------------------------------------------------------------ lifecycle
    async def start(self):
        await self.stt.start()
        self.history.append({"role": "system", "content": self.pb.system_prompt()})
        await self.send_json({"type": "ready", "call_id": self.id, "mode": self.pb.id, "title": self.pb.title,
                              "about": self.pb.context.get("public"),
                              "ai_role": self.pb.ai_role, "slots": self.pb.slots})
        self._turn_loop = asyncio.create_task(self._turn_loop_fn())
        asyncio.create_task(self._prepare_fillers())
        local = self._local_llm_in_play()
        if local:
            # our own model will (or may) answer: prefill its KV cache with the system prompt while the opening line
            # plays, so the first real turn only processes the caller's words (measured 3.5 s -> ~0.8 s first token)
            warm = [self.history[0], {"role": "assistant", "content": self.pb.opening or "."}, {"role": "user", "content": "."}]

            async def prefill():
                try:
                    await local.complete(call_state.to_student_messages(warm), max_tokens=1)
                except Exception as e:
                    log.info("local LLM warm-up skipped: %s", str(e)[:80])
            asyncio.create_task(prefill())
        if self.pb.opening:
            await self._set_state("thinking")
            self.reply_task = asyncio.create_task(self._speak(self.pb.opening, metrics=None))

    async def stop(self, reason: str = "user_ended"):
        if self.ended:
            return
        self.ended = True
        await self._event("call_ended", reason=reason)
        if self.reply_task and not self.reply_task.done():
            self.reply_task.cancel()
        if self.spec:
            self._drop_spec(self.spec)
        if self._warm:
            await self._warm["stream"].cancel()
            self._warm = None
        if self._turn_loop:
            self._turn_loop.cancel()
        await self.stt.close()
        for t in list(self._state_tasks):
            try:
                await asyncio.wait_for(t, 5)
            except Exception:
                pass

    # ------------------------------------------------------------------ audio in
    async def on_audio(self, pcm16: bytes):
        if self.ended:
            return
        # Everything is timestamped on ONE wall clock (call time). Each 32 ms VAD frame is stamped by when it
        # arrived, back-dated by the frames that came after it in the same chunk. Counting samples instead
        # drifts whenever the sender is slightly slower/faster than real time.
        now = self.now()
        self.rec.add_user(now, pcm16)
        await self.stt.send_audio(pcm16)
        self._rms_buf = np.concatenate([self._rms_buf, np.frombuffer(pcm16, np.int16).astype(np.float32)])
        while len(self._rms_buf) >= 512:
            f, self._rms_buf = self._rms_buf[:512], self._rms_buf[512:]
            self.frame_rms.append(float(np.sqrt(np.mean(f * f))))
        probs = self.vad.process(pcm16)
        if self.state == "speaking" and self.paused_at is None and probs:
            # mic loudness while the agent talks = mostly its own voice leaking back (echo): learn its level
            self.echo_rms = (self.echo_rms + self.frame_rms[-len(probs):])[-150:]
        for k, p in enumerate(probs):
            t = now - (len(probs) - 1 - k) * FRAME_MS / 1000
            if p >= settings.vad_threshold:
                if p >= 0.8 and self.state == "listening" and self.now() > self.play_end + 0.3 and len(self.frame_rms) >= len(probs) - k:
                    # the caller's own voice while they hold the floor: calibrates loudness from the first syllable,
                    # so the fast (soft-pause) barge-in works before any STT word has been scored
                    self.vad_levels = (self.vad_levels + [self.frame_rms[k - len(probs)]])[-300:]
                self.speech_run_ms += FRAME_MS
                self.silence_run_ms = 0
                self.last_voice = t
                if not self.in_speech and self.speech_run_ms >= self.tt.vad_speech_start_ms:
                    self.in_speech = True
                    self._finalized_burst = False
                    self._open_warm_voice()
                    self.user_segments.append([t - self.speech_run_ms / 1000, t])
                    if self.turn_start is None:
                        self.turn_start = t - self.speech_run_ms / 1000
                if self.in_speech:
                    self.user_segments[-1][1] = t
                await self._maybe_soft_pause()
                await self._maybe_barge_in()
            else:
                self.silence_run_ms += FRAME_MS
                if (self.in_speech and self.state in ("listening", "speaking") and not self._finalized_burst
                        and self.silence_run_ms >= self.tt.finalize_after_ms):
                    # also while our reply is still playing: "सही है." said over the tail of a read-back was never
                    # finalised and the STT held it until the caller spoke again, 7 s later (live call 2026-12-07)
                    # the caller just stopped: make the STT emit what it has NOW instead of after its own
                    # endpointing (short answers like "हां" otherwise surface ~1-1.5 s later, or never)
                    self._finalized_burst = True
                    self.trace_finalize_t = t
                    asyncio.create_task(self.stt.finalize())
                if self.silence_run_ms >= self.tt.vad_speech_end_ms:
                    self.speech_run_ms = 0
                    self.in_speech = False

    def _is_echo(self) -> bool:
        text = self._turn_text()
        return bool(self.agent_text_now and text and fuzz.partial_ratio(text.lower(), self.agent_text_now.lower()) >= 80
                    and len(text) >= 6)

    async def _maybe_soft_pause(self):
        """Stage 1 (~0.3 s): the caller's own loud voice over ours -> pause playback now, like a person stopping
        mid-word. STT words lag speech by 0.4-1.5 s, so waiting for them made the agent finish its sentence first."""
        if (self.state != "speaking" or self.paused_at is not None or self.false_pauses >= self.tt.soft_pause_max_false
                or self.speech_run_ms < self.tt.soft_pause_min_speech_ms or len(self.frame_rms) < 10):
            return
        # before the caller has spoken at all (interrupting the opening line) there is no level to compare with:
        # an absolute floor for a voice close to the mic. A false pause costs ~1.3 s and resumes mid-word.
        need = self.tt.soft_pause_level_ratio * self.user_level if self.user_level else self.tt.soft_pause_abs_rms
        run = max(3, min(10, self.speech_run_ms // FRAME_MS))     # only the frames of THIS burst, not the quiet before it
        echo = self.echo_rms[:-run] if len(self.echo_rms) > run else []
        if len(echo) < 2 * run:
            # the first ~0.6 s of the call's first line: our echo level is unknown, so loudness can't tell the caller
            # from our own voice; the STT-confirmed barge-in still works here
            return
        if echo:
            # never pause for our own voice coming back through the caller's speakers (a live call paused 5x on
            # it). Compare like with like: a pause fires on how loud ~320 ms of speech is, so the echo is measured
            # the same way, over its own 320 ms windows, and a real interruption must beat its loud ones (p90)
            wins = np.lib.stride_tricks.sliding_window_view(np.asarray(echo, np.float32), run)
            need = max(need, self.tt.soft_pause_echo_ratio * float(np.percentile(np.percentile(wins, 75, axis=1), 90)))
        if float(np.percentile(self.frame_rms[-run:], 75)) < need:
            return                                 # quiet: background voice or our own echo, not the caller
        self.paused_at = self.now()
        await self.send_json({"type": "pause"})
        await self._event("soft_pause")

    async def _resume_if_false_alarm(self):
        """Stage 2 timeout: no confirmed words -> it was a cough/"hmm"; continue exactly where we paused."""
        now = self.now()
        if self.in_speech or now - self.paused_at < self.tt.soft_pause_resume_after_s or now - self.last_voice < self.tt.soft_pause_quiet_s:
            return
        seg = self.user_segments[-1] if self.user_segments else None
        if "?" in (self.agent_text_now or "") and seg is not None and seg[1] - seg[0] >= self.tt.answer_over_question_min_s:
            # the caller spoke while we were ASKING something: that is the answer arriving early ("lock stitch" over
            # "…कौन सी मशीन चाहिए?"), not a cough. Stop and listen; resuming talked over the answer (live call
            # 2026-12-07, twice). The STT words follow in ~1 s and become the turn.
            await self._interrupt("barge_in")
            await self._event("answered_over_question", detail=f"{seg[1] - seg[0]:.2f} s")
            return
        gap = now - self.paused_at
        self.play_end += gap
        if self.agent_segments:
            self.agent_segments[-1][1] += gap
        self.paused_at = None
        self.false_pauses += 1
        await self.send_json({"type": "resume"})
        await self._event("resumed")

    def _loud_burst(self, seg) -> bool:
        """The caller's own voice, close to the mic: >= 0.4 s and at least 60% of their usual loudness."""
        if not self.user_level or seg[1] - seg[0] < self.tt.loud_word_min_s:
            return False
        frames = self.frame_rms[int(seg[0] * 1000 / FRAME_MS): int(seg[1] * 1000 / FRAME_MS) + 1]
        return bool(frames) and float(np.percentile(frames, 75)) >= self.tt.loud_word_level_ratio * self.user_level

    def _real_words(self) -> list[str]:
        """Words heard since the last commit that are not backchannels and not an echo of the agent."""
        text = self._turn_text()
        if self._is_echo():
            return []                      # we're hearing our own voice through the caller's speakers
        words = text.lower().replace(".", " ").replace(",", " ").replace("?", " ").split()
        return [w for w in words if w not in BACKCHANNEL]

    async def _maybe_barge_in(self):
        """VAD says someone is talking; act only once STT confirms real words (noise, other people in
        the room and our own echo produce VAD energy but few confident words)."""
        if self.state not in ("speaking", "thinking"):
            return
        # STT words arrive 0.4-1 s AFTER the speech. Requiring the caller to still be talking at that moment meant a
        # short interruption ("No, should be 5") was never acted on: the agent finished its sentence first. Accept
        # words from a speech burst that ended up to 1.5 s ago, as long as the burst itself was real speech (>= 0.3 s).
        seg = self.user_segments[-1] if self.user_segments else None
        recent = self.in_speech or (seg is not None and self.now() - seg[1] < self.tt.barge_recent_burst_s)
        if not recent or seg is None or (seg[1] - seg[0]) < self.tt.barge_min_burst_s and not self.in_speech:
            return
        need = 2 if self.user_level else 3        # uncalibrated: can't tell caller from background yet
        if any(w.strip(".,?!।") in INTERRUPT_WORDS for w in self._real_words()) and self.state == "speaking":
            need = 1                              # "ruko", "ek minute", "nahi", "lekin": stop now (Vapi-style phrases)
        elif need == 2 and self._loud_burst(seg):
            need = 1                              # one clear word spoken loudly into the mic ("ruko", "sir") is enough
        # words starting within 0.8 s of the turn we just cut are the SAME sentence (we committed mid-utterance):
        # one word is enough evidence, and the undo below merges them back into that turn
        continuation = (self.state in ("thinking", "speaking") and not self.undo_used and self.first_new_word is not None
                        and self.first_new_word - self.committed_until < self.tt.continuation_gap_s
                        and (self.state == "thinking" or self.play_start is None
                             or self.now() - self.play_start < self.tt.continuation_max_played_s))
        if continuation:
            need = 1
        if len(self._real_words() if not continuation else self._turn_text().split()) < need:
            return
        if continuation:
            # we committed too early: the caller paused between sentences and went on (fast replies are often
            # already speaking by then). Reopen the turn and merge, instead of a broken reply + a second turn.
            self.undo_used = True
            await self._interrupt("premature_endpoint")
        elif self.state == "speaking":
            await self._interrupt("barge_in")
        elif not self.undo_used:
            # We committed the turn too early; the caller was still talking. Undo ONCE and keep listening.
            self.undo_used = True
            await self._interrupt("premature_endpoint")

    # ------------------------------------------------------------------ transcripts in
    @property
    def user_level(self) -> float | None:
        # 75th percentile: the caller's own (near, loud) words dominate the top; stray background words
        # caught during the caller's turn sit at the bottom and must not drag the estimate down
        if len(self.level_samples) >= 5:
            return float(np.percentile(self.level_samples, 75))
        if len(self.vad_levels) >= 15:                     # ~0.5 s of the caller's speech, VAD-confirmed
            return float(np.percentile(self.vad_levels, 75))
        return None

    def _word_energy(self, w: dict) -> float | None:
        a, b = int(w["start"] * 1000 / FRAME_MS), int(w["end"] * 1000 / FRAME_MS) + 1
        seg = self.frame_rms[a:b]
        return float(np.percentile(seg, 75)) if seg else None

    def _clean(self, ev: TranscriptEvent) -> str:
        """Rebuild the transcript from words that are (1) confident and (2) near-field, i.e. spoken
        by the caller into the mic rather than by someone across the room."""
        if not ev.words:
            return ev.text.strip()
        kept = []
        for w in ev.words:
            if w.get("confidence", 1) < self.tt.min_word_conf:
                # Low confidence alone isn't noise: Deepgram scores a lone "हां" at 0.2-0.5. Keep it when the agent is
                # silent and the word is loud (the caller, close to the mic); drop it otherwise (fan, TV, echo).
                e = self._word_energy(w)
                loud = e is not None and e >= (0.5 * self.user_level if self.user_level else 1500)
                if not (self.state == "listening" and loud and w.get("confidence", 1) >= 0.15):
                    continue
            if w["end"] <= self.committed_until + 0.02:   # already used in a committed turn (interim->final)
                continue
            if ev.is_final and any(abs(w["start"] - x["start"]) < 0.03 for x in self.final_words[-60:]):
                continue                              # restored by an undo and re-sent by the STT: never twice
            self.pending_word_end = max(self.pending_word_end, w["end"])
            if self.state == "listening" and w["end"] > self.last_voice:
                # the STT heard speech the VAD missed (a quiet "खुद के इस्तेमाल के लिए"): without this the silence and
                # latency clocks ran from the previous VAD voice (a live call logged 10-21 s "endpoints" for ~3 s waits)
                self.last_voice = w["end"]
            if self.first_new_word is None:
                self.first_new_word = w["start"]
            e = self._word_energy(w)
            # Gate only while the AGENT holds the floor: that's when background chatter causes harm
            # (false barge-ins). During the caller's own turn every confident word is accepted.
            gating = self.state in ("speaking", "thinking")
            level = self.user_level
            if gating and e is not None and level and e < self.tt.near_field_ratio * level:
                if ev.is_final:
                    self.dropped_bg_words += 1
                continue
            if e is not None and ev.is_final and not gating:
                self.level_samples = (self.level_samples + [e])[-40:]
            kept.append(w.get("punctuated_word", w["word"]))
        return _strip_false_currency(" ".join(kept).strip())

    async def _on_transcript(self, ev: TranscriptEvent):
        text = self._clean(ev)
        if ev.is_final:
            if text:
                self.trace_final_t = self.now()
                self.finals.append(text)
                if self.state == "listening":
                    self._tick_now.set()                 # decide now, not on the next 40 ms tick
                self.final_confs.append(ev.confidence)
                self.final_words += [w for w in ev.words if w.get("confidence", 1) >= self.tt.min_word_conf]
            self.interim = ""
        else:
            self.interim = text
        if text:
            self.last_text_change = self.now()
            if self.turn_start is None:
                self.turn_start = self.now()
        await self.send_json({"type": "user_partial", "text": self._turn_text()})
        await self._maybe_barge_in()

    def _turn_text(self) -> str:
        return " ".join(self.finals + ([self.interim] if self.interim else [])).strip()

    def _clear_turn(self):
        self.hold_nudged = False
        self.finals, self.final_confs, self.final_words, self.interim, self.turn_start = [], [], [], "", None
        self.first_new_word = None
        self.trace_final_t = None

    # ------------------------------------------------------------------ end-of-turn
    async def _turn_loop_fn(self):
        while not self.ended:
            try:
                await asyncio.wait_for(self._tick_now.wait(), 0.04)
            except asyncio.TimeoutError:
                pass
            self._tick_now.clear()
            try:
                await self._tick()
            except Exception:
                log.exception("turn loop")

    async def _tick(self):
        if self.paused_at is not None:
            if self.state != "speaking":
                self.paused_at = None
            else:
                await self._resume_if_false_alarm()
                if self.paused_at is not None:
                    return                         # paused: playback clock is frozen on the client
        # finish "speaking" when the client has played out all queued audio
        if self.state in ("speaking", "thinking") and self.reply_task and self.reply_task.done() \
                and self.now() >= self.play_end:
            await self._on_reply_played()
            return
        if self.state != "listening":
            return
        text = self._turn_text()
        if not text:
            await self._maybe_rescue()
            await self._call_control()
            return
        last_agent = next((m["content"] for m in reversed(self.history) if m["role"] == "assistant"), "")
        hold = hold_state(text, last_agent)
        if hold:
            budget = self.tt.hold_request_max_ms if hold == "request" else self.tt.hold_max_ms
        else:
            budget = silence_budget_ms(text, last_agent, human_is_pitching=self.pb.ai_role == "customer")
        silence_ms = (self.now() - self.last_voice) * 1000 if not self.in_speech else 0
        if hold and not self.hold_nudged and not self.in_speech and \
                silence_ms >= (300 if hold == "request" else self.tt.hold_nudge_ms):
            # the caller is mid-thought or asked for a moment: a short, natural nudge instead of an answer
            self.hold_nudged = True
            said = await self._play_nudge(hold)
            await self._event("hold_floor", detail=f"{hold} after {silence_ms:.0f} ms: {said or '-'}")
        stable_ms = (self.now() - self.last_text_change) * 1000
        # Path 1: the VAD hears silence. Path 2: VAD keeps firing (fan, TV, people nearby) but no new
        # words have been recognised for a while -> the caller has finished.
        await self._maybe_speculate(text, silence_ms, budget)
        if silence_ms < budget and stable_ms < budget + 900:
            return
        silence_ms = max(silence_ms, stable_ms - 900)
        # acknowledge NOW (before waiting for the STT to finalise): a "जी," is natural even mid-thought
        ack = TurnMetrics(turn=0)
        if not self.spec:
            # no draft yet: the reply will take a while, so a "जी," now is natural. With a draft running the reply is
            # about to start, and a filler in front of it only delays it (the client plays them in order); the
            # latency guard still covers a reply that turns out slow
            await self._play_filler(ack)
        else:
            self.filler_played = None
        self._pending_ack_ms = ack.ack_ms
        heard = self._turn_text()
        ftr = None
        if self.interim:  # ask STT to flush the in-progress segment, wait briefly for it
            t_fin = time.monotonic()
            await self.stt.finalize()
            seen = self._turn_text()
            for _ in range(20):            # Deepgram answers Finalize in ~100-400 ms; cutting at an interim splits turns
                await asyncio.sleep(0.03)
                if not self.interim:
                    break
                if self._turn_text() != seen:      # the last word(s) arrived: redraft on them while the final is in flight
                    seen = self._turn_text()
                    await self._maybe_speculate(seen, (self.now() - self.last_voice) * 1000, budget)
            ftr = None if self.interim else round((time.monotonic() - t_fin) * 1000)
            if self.interim:            # take the interim as-is rather than stall
                self.finals.append(self.interim)
                self.final_confs.append(0.8)
                self.interim = ""
            if not self.finals and heard:   # the final re-scored the words below threshold: trust what we heard
                self.finals, self.final_confs = [heard], [0.6]
        self._pending_ftr = ftr
        final_text = " ".join(self.finals).strip()
        if final_text and _norm_text(final_text) != _norm_text(text):
            # the decision above was made on words that lacked the newest one (STT trails speech by ~0.3 s); the
            # flushed final can change it ("…चाहिए" looked finished, "…चाहिए और" is not): decide again on it
            hold2 = hold_state(final_text, last_agent)
            budget2 = (self.tt.hold_request_max_ms if hold2 == "request" else self.tt.hold_max_ms) if hold2 else \
                silence_budget_ms(final_text, last_agent, human_is_pitching=self.pb.ai_role == "customer")
            if (self.now() - self.last_voice) * 1000 < budget2:
                await self._event("endpoint_reconsidered", detail=f"{final_text[-40:]!r}: wait {budget2} ms")
                return
        await self._commit_turn(silence_ms)

    def set_line(self, source: str):
        """Where the caller's audio comes from. A phone line is quieter than a browser mic: use its own loudness floors
        until the caller's level is calibrated (a browser floor missed quiet phone callers)."""
        self.source = source
        if source == "phone":
            self.tt = dataclasses.replace(self.tt, soft_pause_abs_rms=self.tt.phone_soft_pause_abs_rms,
                                          rescue_floor_rms=self.tt.phone_rescue_floor_rms)

    def _persona_female(self) -> bool:
        return str(self.pb.voice_id).startswith(("pooja", "kavya", "neha", "simran", "priya", "ritu"))

    async def _call_control(self):
        """Silence timeout and max call length (Vapi's silenceTimeoutSeconds / maxDurationSeconds), in the voice of
        whoever the AI is on this call."""
        if self.reply_task and not self.reply_task.done():
            return
        now = self.now()
        quiet = now - max(self.last_voice, self.play_end)
        supplier = self.pb.ai_role == "customer"
        if now > self.max_call_s:
            line = ("अच्छा, मुझे अब जाना है, बाद में बात करते हैं।" if supplier else
                    "माफ़ कीजिए, समय काफ़ी हो गया है, बाकी जानकारी व्हाट्सएप पर भेज देती हूँ। धन्यवाद।")
            await self._event("max_duration")
            return await self._system_line(line, end=True)
        if quiet < self.silence_timeout_s or self.in_speech:
            return
        last_said = next((x["content"] for x in reversed(self.history) if x["role"] == "assistant"), "").lower()
        if supplier and self.silence_prompts == 0 and any(c in last_said for c in CLOSING_CUES + ["काट", "मत करो"]):
            # "फालतू कॉल मत करो।" then silence: a real supplier hangs up, he doesn't ask "hello?"
            self.silence_prompts = 2
            await self._event("silence_timeout")
            rakh = "रखती" if self._persona_female() else "रखता"
            return await self._system_line(f"ठीक है, फ़ोन {rakh} हूँ।", end=True)
        if self.silence_prompts == 0:
            self.silence_prompts = 1
            await self._event("silence_check")
            await self._system_line("हेलो? बोलो, सुनाई दे रहा है?" if supplier else "हेलो? क्या आप लाइन पर हैं?", end=False)
        elif self.silence_prompts == 1:
            self.silence_prompts = 2
            await self._event("silence_timeout")
            rakh = "रखती" if self._persona_female() else "रखता"
            await self._system_line(f"अरे, कुछ बोल ही नहीं रहे, फ़ोन {rakh} हूँ।" if supplier else
                                    "लगता है लाइन में दिक्कत है, मैं बाद में कॉल करती हूँ। धन्यवाद, नमस्ते।", end=True)

    async def _system_line(self, text: str, end: bool):
        await self._set_state("thinking")

        async def run():
            await self._speak(text, None)
            if end:
                self.pending_tags = ["END_CALL"]
        self.reply_task = asyncio.create_task(run())

    async def _maybe_rescue(self):
        """The caller spoke (VAD) but the stream gave no words: short answers like "हां" after the agent stops are
        sometimes never emitted by streaming STT, and the call goes silent. Step 1 (0.5 s after they stop): ask
        the stream to finalize. Step 2 (0.7 s later, still nothing): transcribe that clip in batch mode."""
        if not self.user_segments or self.in_speech or self.rescue_task:
            return
        i = len(self.user_segments) - 1
        s, e = self.user_segments[i]
        now = self.now()
        if i <= self.rescue_seg and self.rescue_t == 0.0:
            return
        if i > self.rescue_seg:
            # only real caller speech: long enough, while the agent was silent, and loud enough to be the caller
            # (an answer may START over the agent's last syllable: browser playback lags our clock slightly)
            if e - s < self.tt.rescue_min_burst_s or now - e < self.tt.rescue_finalize_after_s or e < self.play_end + 0.2:
                return
            s = max(s, self.play_end - 0.3)
            seg = self.frame_rms[int(s * 1000 / FRAME_MS): int(e * 1000 / FRAME_MS) + 1]
            loud = float(np.percentile(seg, 75)) if seg else 0.0
            floor = 0.5 * self.user_level if self.user_level else self.tt.rescue_floor_rms
            self.rescue_seg = i
            if loud < floor:
                return
            self.rescue_t = now
            await self.stt.finalize()
            return
        if now - self.rescue_t < self.tt.rescue_batch_after_s:
            return
        self.rescue_t = 0.0
        if not hasattr(self.stt, "rescue"):
            return
        pcm = self._mic_clip(s - 0.25, e + 0.25)

        async def run():
            try:
                text, conf = await self.stt.rescue(pcm)
            except Exception as ex:
                log.info("asr rescue failed: %s", ex)
                return
            finally:
                self.rescue_task = None
            if not text or conf < self.tt.rescue_min_conf or self._turn_text() or self.state != "listening":
                return
            last_agent = next((m["content"] for m in reversed(self.history) if m["role"] == "assistant"), "")
            if last_agent and fuzz.partial_ratio(text.lower(), last_agent.lower()) >= 80:
                return                          # our own voice leaking back
            self.finals.append(text)
            self.final_confs.append(conf)
            self.turn_start, self.last_text_change = s, self.now() - 1.0     # already silent: commit right away
            await self._event("asr_rescue", detail=text[:60])
        self.rescue_task = asyncio.create_task(run())

    def _mic_clip(self, a: float, b: float) -> bytes:
        """Caller audio between call-times a and b (16 kHz PCM16)."""
        sr, parts = settings.mic_sample_rate, []
        for start, x in self.rec.user_chunks[::-1]:
            end = start + len(x) / sr
            if end < a:
                break
            if start > b:
                continue
            parts.append(x[max(0, int((a - start) * sr)): max(0, int((b - start) * sr))])
        return b"".join(p.tobytes() for p in parts[::-1])

    async def _commit_turn(self, endpoint_ms: float):
        self.silence_prompts = 0
        text = " ".join(self.finals).strip()
        if not text:
            self._clear_turn()
            return
        self.rescue_t, self.rescue_seg = 0.0, len(self.user_segments) - 1     # these words arrived: nothing to rescue
        self.prev_committed_until = self.committed_until
        self.committed_until = max(self.committed_until, self.pending_word_end)
        conf = sum(self.final_confs) / len(self.final_confs) if self.final_confs else 1.0
        self.low_conf_streak = self.low_conf_streak + 1 if conf < call_state.LOW_ASR_CONF else 0
        final_t = self.trace_final_t
        entry = TranscriptEntry("user", text, self.turn_start or self.last_voice, self.last_voice, round(conf, 3),
                                words=self.final_words)
        self.transcript.append(entry)
        self.history.append({"role": "user", "content": text})
        await self.send_json({"type": "user_final", "text": text, "confidence": round(conf, 2)})
        self._clear_turn()

        m = TurnMetrics(turn=len(self.metrics) + 1, endpoint_ms=round(endpoint_ms), overlap=self.turn_held,
                        ftr_ms=self._pending_ftr,
                        # the final can arrive BEFORE the voice ends when the last bit of voice yields no words ("…हो पा" +
                        # a trailing syllable: -732 ms in call 165551); the text was ready, so the STT cost is 0
                        stt_final_ms=max(0, round((final_t - self.last_voice) * 1000)) if final_t else None,
                        untranscribed_tail_ms=(round((self.last_voice - final_t) * 1000)
                                               if final_t and final_t < self.last_voice else None),
                        commit_ms=round((self.now() - self.last_voice) * 1000), at_s=round(self.last_voice, 3))
        self.turn_held = False
        self.metrics.append(m)
        snapshot = json.dumps(self.pb.slots, sort_keys=True, ensure_ascii=False)
        prev_user = [x["content"] for x in self.history[:-1] if x["role"] == "user"]
        hints = self._turn_hints(text, conf, self.low_conf_streak, self.slot_snapshots + [snapshot], prev_user)
        self.slot_snapshots.append(snapshot)
        last_agent = next((x["content"] for x in reversed(self.history[:-1]) if x["role"] == "assistant"), "")
        self.lead_before = (self.pb.lead, dict(self.pb.slots))          # restored if this turn is reopened
        call_state.commit_turn(self.pb, text, last_agent)            # the lead form takes the caller's words
        if self.pb.lead is not None:
            await self.send_json({"type": "slots", "slots": self.pb.slots})
        if self.pb.ai_role == "agent":
            emo = caller_emotion(text, self.tracker_sentiment)
            if emo != self.caller_emotion:
                self.caller_emotion = emo
                pace = self._voice_pace()
                await self._event("caller_emotion", detail=(f"{emo} → {EMOTION_LABEL[emo]}" if emo else "neutral → normal")
                                  + (f", pace {pace:.2f}" if pace else ""))
        spec, self.spec = self.spec, None
        if spec and not (spec["key"] == _norm_text(text) and _hint_key(spec["hints"]) == _hint_key(hints)):
            self._drop_spec(spec)                    # the caller kept talking / the words changed: discard the draft
            spec = None
        speed = getattr(self.tts, "set_pace", None)
        if speed and (FASTER.search(text) or SLOWER.search(text)):
            new = speed(+0.15 if FASTER.search(text) and not SLOWER.search(text) else -0.15)
            self.pace_from_caller = True
            await self._event("speech_rate", detail=f"pace {new:.2f}")
            hints += "\nThe caller asked you to change your speaking speed; it has been changed. Just say 'जी' and continue."
            if spec:
                self._drop_spec(spec)
                spec = None
        self._spawn_state_update()
        await self._set_state("thinking")
        if spec and (ABUSE.search(text) or HANGUP.search(text)) and self.pb.ai_role == "agent":
            self._drop_spec(spec)
            spec = None
        if self.pb.ai_role == "agent" and ABUSE.search(text):
            self.abuse_strikes += 1
            await self._event("abuse", detail=str(self.abuse_strikes))
            self.reply_task = asyncio.create_task(self._abuse_reply())
        elif self.pb.ai_role == "agent" and HANGUP.search(text):
            self.reply_task = asyncio.create_task(self._goodbye())
        else:
            if spec:
                self.spec_hits += 1
                m.speculative = True
                m.draft_lead_ms = round((self.now() - spec.get("t", self.now())) * 1000)
            self.reply_task = asyncio.create_task(self._reply(hints, m, t_last_voice=self.last_voice, spec=spec))
        m.ack_ms, self._pending_ack_ms = self._pending_ack_ms, 0

    def _guard(self, phrase: str) -> str | None:
        """Output grounding: the agent may only state a quantity or city the caller actually said (or the city on
        the enquiry). When STT garbles "ढाई हज़ार मीटर" into "Dehai haza meter", the LLM fills the gap with an
        invented value ("तो 100 मीटर, सही है?", "दिल्ली में?"), and a "yes" from a distracted caller turns that
        into a wrong lead. Returns a safe re-ask to speak instead, or None if the phrase is grounded."""
        self.guard_kind = "guard_ungrounded"
        if self.pb.id == "seller_pitch":
            if SELLER_FORBIDDEN.search(phrase):
                return "ये सब हम मीटिंग में आराम से सेट कर देंगे। आपके लिए कल कौन सा टाइम ठीक रहेगा?"
            from app.agent.claims import pick_claim, unapproved_promise
            why = unapproved_promise(phrase)
            if why:
                # an outcome nobody approved ("kam molbhav", "sales double", "50 leads"): say the approved claim instead
                self.guard_kind = "guard_unapproved_claim"
                f = (self.pb.flow or {}).get("fields") or {}
                return pick_claim((f.get("pain_point") or {}).get("value"), (f.get("lead_source") or {}).get("value"))["text"]
            for m in re.finditer(r"(?:₹|rs\.?|रु\.?)\s*([\d,]+)|([\d,]+)\s*(?:रुपये|रुपए|rupees|rs\b|₹)", phrase, re.I):
                v = float((m.group(1) or m.group(2)).replace(",", "") or 0)
                if v and v not in SELLER_ALLOWED_RUPEES:
                    return "प्लान 2,999 रुपये महीने का है, प्लस GST, और ये रेट फिक्स है।"
            return None
        if self.pb.id != "buyer_qualification":
            return None
        callers = [m["content"] for m in self.history if m["role"] == "user"]
        heard = [q["value"] for c in callers for q in extract_quantities(c)]
        # Asking to CONFIRM a value is the safe protocol ("ढाई हज़ार" garbled to "Dehai haza": the LLM's "2,500 मीटर,
        # सही है?" was right). Stating an unheard value as fact is what we block.
        asking = "?" in phrase
        for q in ([] if asking else extract_quantities(phrase)):
            if q["unit"] and not any(abs(q["value"] - v) < 1e-6 for v in heard):
                unit = {"meter": "मीटर", "piece": "पीस", "kg": "किलो", "tonne": "टन"}.get(q["unit"], q["unit"])
                return f"सॉरी, क्वांटिटी ठीक से सुनाई नहीं दी। कितने {unit} चाहिए, एक बार बता दीजिए?"
        city = match_city(phrase)
        if city:
            known = {self.pb.context.get("city")} | {c[0] for c in map(match_city, callers) if c}
            if city[0] not in known:
                return "सॉरी, डिलीवरी किस शहर में चाहिए?"
        return None

    def _turn_hints(self, text: str, conf: float, streak: int, snapshots: list[str], prev_user: list[str]) -> str:
        """Pure: the private hints for a caller turn (shared by the commit and the speculative draft, so a draft is
        reused only if the model would have seen exactly the same input)."""
        last_agent = next((x["content"] for x in reversed(self.history) if x["role"] == "assistant"), "")
        hints = call_state.hints_for_turn(self.pb, text, conf, streak, last_agent)
        if any(len(text) > 25 and fuzz.token_set_ratio(text, p) >= 55 for p in prev_user[-4:]):
            # the caller is asking the same thing again: our last answer missed it (live call: asked 4x)
            hints += ("\nREPEATED QUESTION: the caller already asked this and your answer did not address it. Answer "
                      "EXACTLY what they are asking now, in different words, in one or two sentences.")
        if self.now() > self.max_call_s - 60:
            # soft limit a minute before the hard stop: close naturally instead of being cut off
            hints += ("\nWRAP UP: you need to leave soon. End naturally in this reply or the next one."
                      if self.pb.ai_role == "customer" else
                      "\nWRAP UP: the call is near its time limit. Move to the close now: confirm the next step in one "
                      "sentence and thank them.")
        emo = caller_emotion(text, self.tracker_sentiment) if self.pb.ai_role == "agent" else None
        if emo:
            hints += EMOTION_STYLE[emo]
        if self.pb.ai_role == "agent" and len(snapshots) >= 4 and len(set(snapshots[-4:])) == 1:
            # three caller turns in a row added nothing: stop re-asking, move to another channel
            hints += ("\nSTUCK: the last 3 exchanges added no new information (likely a bad line or unclear audio). "
                      "Do NOT repeat the same question. Offer to continue on WhatsApp ([[WHATSAPP]]) or a human colleague.")
        return hints

    def _local_llm_in_play(self):
        """Our own (local) model if it is first in line: first in the chain, or every member before it is in
        cooldown (e.g. Sarvam out of credit, Groq rate-limited)."""
        members = getattr(self.llm, "members", None) or []
        available = self.llm._available() if hasattr(self.llm, "_available") else members
        for m in available:
            if m.provider in ("mlx", "ollama", "vllm"):
                return m
            break
        return None

    def _student(self) -> bool:
        return getattr(self.llm, "members", [None])[0] is not None and self.llm.members[0].provider in ("ollama", "vllm", "mlx")

    async def _maybe_speculate(self, text: str, silence_ms: float, budget: int):
        """Draft the reply on stable words ~150 ms into the pause. If the caller really is done (most of the time),
        the commit reuses the draft and skips LLM first-token time (and part of the first sentence); if they keep
        talking or the words change, the draft is cancelled. Off for on-device models (compute) and for turns with
        side effects (speed change, hang-up, abuse)."""
        # Re-measured on a live call (2026-12-02): the STT's FINAL arrives a median 541 ms after the caller's last
        # voice, while the interim already holds the words. So the draft starts on the interim once the VAD has
        # heard ~150 ms of silence and the turn is not a hold; when the final arrives with the same words (the usual
        # case) the commit reuses the draft and the LLM's first-token time is hidden behind the STT's. A mismatch
        # just cancels the draft (its HTTP stream is closed at once). Off for on-device models (compute).
        # a confident end of turn (short budget: "हां", "कुछ भी चलेगा.") commits ~200-250 ms into the pause, before the
        # interim catches up with the speech; waiting for it missed the draft on 5 of 15 turns of call 164447. Then
        # draft at 100 ms and accept a lagging interim: when the final adds a word, the finalize loop redrafts on it
        confident = budget <= settings.endpoint_silence_ms
        if not self.speculate or self._student() or silence_ms < (100 if confident else 150) or self.in_speech:
            return
        if budget >= self.tt.hold_max_ms:            # the caller is mid-thought or asked for a moment: no draft
            return
        if self.pending_word_end < self.last_voice - (0.6 if confident else 0.25):
            # the STT has not caught up with the end of the speech yet (interims trail by ~0.35 s): a draft now
            # would miss the last word and be thrown away, at the price of a whole prompt of input tokens
            return
        if FASTER.search(text) or SLOWER.search(text) or HANGUP.search(text) or ABUSE.search(text):
            return
        key = _norm_text(text)
        if self.spec and self.spec["key"] == key:
            return
        if self.spec:
            self._drop_spec(self.spec)
        confs = self.final_confs + ([0.8] if self.interim else [])
        conf = sum(confs) / len(confs) if confs else 1.0
        streak = self.low_conf_streak + 1 if conf < call_state.LOW_ASR_CONF else 0
        snapshots = self.slot_snapshots + [json.dumps(self.pb.slots, sort_keys=True, ensure_ascii=False)]
        prev_user = [x["content"] for x in self.history if x["role"] == "user"]
        hints = self._turn_hints(text, conf, streak, snapshots, prev_user)
        msgs = call_state.build_messages(self.history + [{"role": "user", "content": text}], hints)
        q: asyncio.Queue = asyncio.Queue()

        spec: dict = {"key": key, "hints": hints, "q": q, "voice": None, "t": self.now()}
        pace = self._voice_pace()

        async def prefetch(phrase: str):
            # the caller is still silent: synthesise the first phrase now, so its audio is waiting at the commit
            try:
                stream = await self.tts.new_stream(self.pb.voice_id, "hi", pace=pace)
                spec["voice"] = PrefetchedVoice(stream, phrase, pace)
                await stream.push_text(phrase)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.info("voice prefetch failed: %s", e)

        async def run():
            text, fetch = "", None
            try:
                async with aclosing(self.llm.stream(msgs)) as g:
                    async for tok in g:
                        q.put_nowait(tok)
                        if fetch is None and self.prefetch_voice:
                            text += tok
                            phrase = first_phrase(text, self.voice_needs_sentences)
                            if phrase and phrase.strip():
                                fetch = asyncio.create_task(prefetch(phrase))
                q.put_nowait(_SPEC_END)
                if fetch is None and self.prefetch_voice and text.strip() and "[[" not in text:
                    # a short reply with no early phrase end is pushed whole when the stream ends: prefetch that
                    whole = STRAY_TAG.sub("", MARKDOWN.sub("", TAG_RE.sub("", normalize_tags(text)))).strip()
                    if whole and not NARRATION.match(whole):
                        fetch = asyncio.create_task(prefetch(spoken_hindi(whole) if self.voice_needs_sentences else whole))
                if fetch:
                    await fetch
            except asyncio.CancelledError:
                if fetch:
                    fetch.cancel()
                raise
            except Exception as e:
                q.put_nowait(e)
        spec["task"] = asyncio.create_task(run())
        self.spec = spec
        self.spec_started += 1

    def _drop_spec(self, spec: dict | None):
        """Throw a draft away: its model stream and any voice it prefetched."""
        if not spec:
            return
        spec["task"].cancel()
        v = spec.get("voice")
        if v is not None:
            spec["voice"] = None
            asyncio.ensure_future(v.cancel())

    def _spawn_state_update(self):
        if self._state_tasks or self.state_llm is None:     # one in flight is enough / disabled on-device
            return

        async def run():
            out = await call_state.update(self.state_llm, self.pb, self.history)
            if out:
                self.tracker_sentiment = out.get("sentiment")
                await self.send_json({"type": "slots", "slots": self.pb.slots,
                                      "confidence": out.get("understanding_confidence"),
                                      "sentiment": out.get("sentiment"), "needs_human": out.get("needs_human")})
        t = asyncio.create_task(run())
        self._state_tasks.add(t)
        t.add_done_callback(self._state_tasks.discard)

    # ------------------------------------------------------------------ reply generation
    def _repeats_recent(self, phrase: str) -> bool:
        """The first sentence of a new reply is (nearly) one of our last two replies (a live persona said
        "फिर से इंडियामार्ट?" six times in a row)."""
        a = _norm_text(phrase)
        if len(a) < 6:
            return False
        caller = next((x["content"] for x in reversed(self.history) if x["role"] == "user"), "")
        if REPEAT_ASKED.search(caller):
            # "repeat कर दीजिए" / "नहीं नहीं, …, Calcutta ना?": saying it again IS the answer. Blocking it regenerated the
            # reply and doubled the model time (2.2 s turn, call 20261208-180050)
            return False
        recent = [_norm_text(x["content"]) for x in self.history if x["role"] == "assistant"][-2:]
        return any(r and fuzz.partial_ratio(a, r) >= 88 for r in recent)

    def _voice_pace(self) -> float | None:
        base = getattr(self.tts, "pace", None)
        if base is None:
            return None
        if self.pb.id != "trainer":
            if getattr(self, "pace_from_caller", False):
                return base                          # the caller asked for this speed: no mood ever slows it again
            return round(min(1.5, max(0.85, base + EMOTION_PACE.get(self.caller_emotion or "", 0.0))), 2)
        return mood_pace(base, self.pb.context.get("archetype"), self.pb.slots)

    def _open_warm_voice(self):
        """The caller started talking: open the next reply's TTS socket now. Connect + config is 160-300 ms; opened
        at reply time it was on the critical path whenever the LLM answered first (TTS first-audio p90 1,015 ms)."""
        if self._warm or self.ended:
            return
        pace = self._voice_pace()

        async def run():
            try:
                stream = await self.tts.new_stream(self.pb.voice_id, "hi", pace=pace)
                self._warm = {"stream": stream, "pace": pace, "t": time.monotonic()}
            except Exception as e:
                log.warning("warm TTS open failed: %s", e)
        self._warm = {"pending": asyncio.create_task(run())}

    async def _take_voice(self, m: TurnMetrics):
        """The warm socket if it matches this reply's pace and is fresh, else a new one."""
        pace, w, self._warm = self._voice_pace(), self._warm, None
        if w and "pending" in w:
            try:
                await asyncio.wait_for(asyncio.shield(w["pending"]), 0.05)
            except Exception:
                pass
            w, self._warm = self._warm, None
            if w and "pending" in w:
                w = None
        if w and w.get("pace") == pace and time.monotonic() - w["t"] < WARM_MAX_S:
            m.warm_voice = True
            return w["stream"]
        if w:
            await w["stream"].cancel()
        return await self.tts.new_stream(self.pb.voice_id, "hi", pace=pace)

    def _persona_violation(self, phrase: str) -> str | None:
        """Practice calls: the supplier is about to break character, coach the trainee, or offer the meeting itself
        (the same rules that filter the persona training data)."""
        if self.pb.id != "trainer":
            return None
        return persona_rules.live_violation(phrase, " ".join(x["content"] for x in self.history if x["role"] == "user"))

    async def _reply(self, hints: str, m: TurnMetrics, t_last_voice: float, spec: dict | None = None,
                     retry: bool = False):
        t_commit = time.monotonic()
        # hints go BEFORE the caller's latest words, so the model's last input is always the caller
        # local / fine-tuned students are served in the format they were trained on
        msgs = call_state.build_messages(self.history, hints, student=self._student())

        if spec is None:
            # the LLM request goes out FIRST; the voice (a warm socket, or a fresh 160-300 ms connect) is taken while
            # the model works on its first token. These used to run one after the other.
            spec = {"q": asyncio.Queue()}

            async def fetch(q=spec["q"]):
                try:
                    async with aclosing(self.llm.stream(msgs)) as g:
                        async for x in g:
                            q.put_nowait(x)
                    q.put_nowait(_SPEC_END)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    q.put_nowait(e)
            spec["task"] = asyncio.create_task(fetch())

        async def tokens():
            while True:                              # the LLM stream (or a speculative draft, already partly generated)
                x = await spec["q"].get()
                if x is _SPEC_END:
                    return
                if isinstance(x, Exception):
                    raise x
                yield x
        try:
            self.tts_stream = await self._take_voice(m)
        except BaseException:
            spec["task"].cancel()
            raise
        audio_task = asyncio.create_task(self._pump_audio(self.tts_stream, m, t_last_voice))
        stream = self.tts_stream

        async def latency_guard():
            # tail latency: if no reply audio has started LATENCY_GUARD_S after the commit (backup models, a slow
            # vendor), acknowledge now instead of leaving dead air (a live call sat 8 s in silence after "हम्म,")
            await asyncio.sleep(LATENCY_GUARD_S)
            if getattr(stream, "first_push", None) is None and self.tts_stream is stream and not retry:
                await self._play_filler(m, force=True)
                if self.filler_played:
                    await self._event("latency_guard", detail=f"no reply audio after {LATENCY_GUARD_S:.1f} s: '{self.filler_played}'")
        guard = asyncio.create_task(latency_guard())
        audio_task.add_done_callback(lambda _: guard.cancel())
        full, buf, first_tok, first_push = "", "", None, None
        rest, pushed_first, guarded, repeated, violated = "", False, None, False, None
        held = ""           # a too-short first comma piece ("जी,"), held so the repeat guard can judge it
        sentences, total_chars, capped = 0, 0, False
        ack_stripped = False
        adopted_checked = False      # the first pushed phrase was compared with the draft's prefetched voice
        try:
            # aclosing: leaving this loop early (cap, guard, regenerate, barge-in) closes the LLM stream at once
            async with aclosing(tokens()) as token_stream:
                async for tok in token_stream:
                    if guarded or capped or repeated or violated:
                        break
                    if first_tok is None:
                        first_tok = time.monotonic()
                        m.llm_ttft_ms = round((first_tok - t_commit) * 1000)
                        m.first_token_ms = round((self.now() - t_last_voice) * 1000)
                        m.model = getattr(self.llm, "last_used", None) or getattr(self.llm, "name", None)
                    full += tok
                    buf = normalize_tags(buf + tok)
                    # don't speak tags; hold back a partial "[[" until we know
                    if "[[" in buf and "]]" not in buf[buf.index("[["):]:
                        continue
                    buf = TAG_RE.sub("", buf)
                    if first_push is None and self.filler_played and not ack_stripped:
                        m_ack = ACK_LEAD.match(buf)
                        if m_ack and m_ack.end() == len(buf):
                            continue                              # only "जी," so far: wait before speaking it
                        if m_ack:
                            buf = buf[m_ack.end():]               # the filler already said it
                        if buf.strip():
                            ack_stripped = True
                    while True:
                        # the FIRST phrase may break at an early comma so audio starts sooner; later ones need 25+ chars
                        # chunked voices (Bulbul) synthesise each push separately: give them whole sentences, never
                        # comma pieces, or prosody resets mid-sentence. Streaming voices (Cartesia/Kokoro) can start early.
                        sentence_only = self.voice_needs_sentences
                        # Bulbul: the first clause ("जी, ठीक है,") may go out alone so audio starts ~300 ms sooner; after
                        # that only whole sentences (each push is synthesised separately; comma pieces sound choppy)
                        min_comma = (8 if first_push is None else 10**6) if sentence_only else (2 if first_push is None else 25)
                        mt = phrase_end(buf, min_comma)
                        if not mt:
                            break
                        phrase, buf = buf[: mt.end()], buf[mt.end():]
                        if not mt.group(2):
                            sentences += 1
                        if NARRATION.match(phrase):
                            await self._event("narration_dropped", detail=phrase.strip()[:80])
                            continue
                        if first_push is None:
                            first_push = time.monotonic()
                            self.tts_stream.first_push = first_push
                        phrase = STRAY_TAG.sub("", MARKDOWN.sub("", phrase))
                        total_chars += len(phrase)
                        if not mt.group(2) and (total_chars >= MAX_REPLY_CHARS or sentences >= MAX_REPLY_SENTENCES):
                            capped = True
                        if (not mt.group(2) and self.pb.ai_role == "agent"
                                and phrase.rstrip().rstrip("\"')").endswith(("?", "؟"))):
                            # ONE question per reply, enforced: everything after it is a second question or, worse, the
                            # model answering for the caller ("500 piece? Theek hai, 500 piece… Indore?", gpt-oss)
                            capped = True               # say up to this sentence, then stop (counted BEFORE grouping:
                                                        # grouped text used to bypass the cap -> 27-41 s monologues)
                        if sentence_only and first_push is not None and pushed_first:
                            # after the first sentence, collect the rest and synthesise it as ONE segment: the LLM finishes
                            # long before sentence 1 has played, and one segment keeps the intonation continuous
                            rest += phrase
                            if len(rest) < 160 and not capped:
                                continue
                            phrase, rest = rest, ""
                        if not pushed_first and not retry:
                            probe = held + phrase
                            m_lead = ACK_LEAD.match(probe)
                            core = probe[m_lead.end():] if m_lead else probe
                            if mt.group(2) and len(_norm_text(core)) < 12:
                                # streaming voices (Kokoro) start at the first comma: "जी," alone can't be checked for
                                # repetition (a live call asked the same read-back 3x); wait for the next piece
                                held = probe
                                continue
                            phrase, held = probe, ""
                        bad = self._persona_violation(phrase)
                        if bad and not pushed_first and not retry:
                            violated = bad                        # nothing spoken yet: regenerate once with the fix
                            break
                        if bad:                                   # the retry broke it too, or mid-reply: drop it, stop
                            await self._event("persona_guard", detail=f"{bad}: {phrase.strip()[:80]}")
                            if pushed_first:
                                capped, full = True, self.agent_text_now
                            else:
                                guarded = "अच्छा, बोलिए।"          # never leave the trainee in silence
                            break
                        if not pushed_first and not retry and self._repeats_recent(phrase):
                            repeated = True                       # nothing spoken yet: regenerate once, differently
                            break
                        pushed_first = True
                        safe = self._guard(phrase)
                        if safe:
                            await self._event(getattr(self, "guard_kind", "guard_ungrounded"), detail=phrase.strip()[:80])
                            guarded = safe
                            break
                        phrase = spoken_hindi(phrase) if sentence_only else phrase
                        self.agent_text_now += phrase
                        pre = spec.get("voice") if not adopted_checked else None
                        adopted_checked = True
                        # same words AND same voice pace: the caller's mood (read at the commit) can change the pace
                        if pre is not None and pre.text == phrase and not pre.failed and pre.pace == self._voice_pace():
                            # this exact phrase was synthesised during the caller's silence: play it now, and send the
                            # rest of the reply down the same stream (the socket taken for this reply is not needed)
                            spec["voice"] = None
                            audio_task.cancel()
                            await self.tts_stream.cancel()
                            pre.first_push = first_push
                            m.prefetched_ms = pre.ready_ms()
                            self.tts_stream = stream = pre
                            audio_task = asyncio.create_task(self._pump_audio(pre, m, t_last_voice))
                            audio_task.add_done_callback(lambda _: guard.cancel())
                        else:
                            await self.tts_stream.push_text(phrase)
                        if capped:
                            break
            spec["task"].cancel()                   # capped/guarded: stop generating the rest (no-op when finished)
            if violated:
                spec["task"].cancel()
                await self.tts_stream.cancel()
                audio_task.cancel()
                await self._event("persona_guard", detail=f"{violated}: regenerated")
                return await self._reply(hints + "\n" + persona_rules.LIVE_FIX[violated], m, t_last_voice, retry=True)
            if repeated:
                spec["task"].cancel()
                await self.tts_stream.cancel()
                audio_task.cancel()
                await self._event("repeat_regenerated")
                return await self._reply(hints + REPEAT_HINT, m, t_last_voice, retry=True)
            buf = STRAY_TAG.sub("", MARKDOWN.sub("", TAG_RE.sub("", buf))).strip()
            if NARRATION.match(buf):
                buf = ""
            buf = (held + rest + " " + buf).strip()
            if not pushed_first and not retry and buf and self._repeats_recent(buf):
                # the whole reply arrived before any piece was spoken (short replies, streaming voices): same check
                await self.tts_stream.cancel()
                audio_task.cancel()
                await self._event("repeat_regenerated")
                return await self._reply(hints + REPEAT_HINT, m, t_last_voice, retry=True)
            if capped:
                # keep any tag the model already emitted; drop the unspoken remainder (and remember only what was said)
                tags_seen = TAG_RE.findall(normalize_tags(full))
                buf, full = "", self.agent_text_now + "".join(f"[[{x}]]" for x in tags_seen)
            if buf and self._persona_violation(buf):
                await self._event("persona_guard", detail=f"{self._persona_violation(buf)}: {buf[:80]}")
                buf, full = "", self.agent_text_now
            if buf and not guarded:
                safe = self._guard(buf)
                if safe:
                    await self._event(getattr(self, "guard_kind", "guard_ungrounded"), detail=buf[:80])
                    guarded = safe
            if guarded:
                buf, full = guarded, (self.agent_text_now + " " + guarded).strip()
            said_now = self.agent_text_now.strip()
            if self.filler_played and said_now == self.filler_played.strip():
                said_now = ""                     # the instant "जी," acknowledgement is not an answer
            if not buf and not said_now:
                # the reply was ONLY a hidden tag: never hand off / hang up / switch channel in silence (a live
                # "मुझे इंसान से बात करनी है" got [[HANDOFF]] alone and the call ended without a word)
                tag = next(iter(TAG_RE.findall(normalize_tags(full))), None)
                line = TAG_LINES.get(("customer" if self.pb.ai_role == "customer" else "agent", tag))
                if line:
                    buf = line
                    full = line + f" [[{tag}]]"
            if self.voice_needs_sentences:
                buf = spoken_hindi(buf)
            if buf:
                if first_push is None:
                    self.tts_stream.first_push = time.monotonic()
                self.agent_text_now += buf
                await self.tts_stream.push_text(buf)
            await self.tts_stream.end_text()
            await audio_task
        except asyncio.CancelledError:
            audio_task.cancel()
            spec["task"].cancel()
            raise
        except Exception as e:
            log.exception("reply failed")
            spec["task"].cancel()
            audio_task.cancel()
            await self._event("error", detail=str(e)[:200])
            return
        finally:
            v = spec.get("voice")
            if v is not None:                          # prefetched for a first phrase the reply did not say
                spec["voice"] = None
                asyncio.ensure_future(v.cancel())
        full = normalize_tags(full)
        self.pending_tags = TAG_RE.findall(full)
        spoken = STRAY_TAG.sub("", MARKDOWN.sub("", TAG_RE.sub("", full))).strip()
        if self.voice_needs_sentences:
            spoken = spoken_hindi(spoken)            # history = what the caller actually heard
        if self.filler_played:
            spoken = f"{self.filler_played} {ACK_LEAD.sub('', spoken, count=1)}".strip()
        # keep the tag in history when nothing was spoken, so no message is ever empty
        self.history.append({"role": "assistant", "content": spoken or full.strip() or "(silence)"})
        self.transcript.append(TranscriptEntry("assistant", spoken, self.play_start or self.now(), self.play_end))
        await self.send_json({"type": "agent_text", "text": spoken, "interrupted": False})
        await self.send_json({"type": "metrics", **m.__dict__})

    async def _prepare_fillers(self):
        """Synthesise the acknowledgement fillers and hold nudges in this call's voice while the opening line plays."""
        role = "customer" if self.pb.ai_role == "customer" else "agent"
        for text in {t for k, ts in NUDGES.items() if k[0] == role for t in ts}:
            try:
                s = await self.tts.new_stream(self.pb.voice_id, "hi")
                await s.push_text(text)
                await s.end_text()
                pcm = b"".join([a async for a in s.audio()])
                if pcm:
                    self.nudges[text] = pcm[: int(settings.tts_sample_rate * 2 * 1.6)]
            except Exception as e:
                log.info("nudge synthesis failed: %s", e)
        for text in FILLERS[role]:
            try:
                s = await self.tts.new_stream(self.pb.voice_id, "hi")
                await s.push_text(text)
                await s.end_text()
                pcm = b"".join([a async for a in s.audio()])
                if pcm:
                    self.fillers[text] = pcm[: int(settings.tts_sample_rate * 2 * 0.9)]   # cap at 0.9 s
            except Exception as e:
                log.info("filler synthesis failed: %s", e)

    async def _play_nudge(self, kind: str) -> str | None:
        """Play a pre-synthesised hold nudge now; the caller keeps the floor (no state change, no LLM)."""
        role = "customer" if self.pb.ai_role == "customer" else "agent"
        pool = [t for t in NUDGES.get((role, kind), []) if t in self.nudges and t != self.last_nudge]
        if not pool:
            return None
        text = random.choice(pool)
        pcm = self.nudges[text]
        self.last_nudge = self.agent_text_now = text
        start = max(self.now(), self.play_end)
        self.agent_segments.append([start, start + len(pcm) / 2 / settings.tts_sample_rate])
        self.rec.add_agent(start, pcm, settings.tts_sample_rate)
        self.play_end = self.agent_segments[-1][1]
        await self._begin_seg("nudge")
        await self._send_audio(self.gen, pcm)
        return text

    async def _play_filler(self, m: TurnMetrics, force: bool = False):
        """Play a short acknowledgement right away; the real reply queues behind it on the client.
        force=True: the latency guard (the reply is late, so silence would be worse than an acknowledgement)."""
        if not force:
            self.filler_played = None
        elif self.filler_played:
            return
        choices = [f for f in self.fillers if f != self.last_filler]
        # only after a substantive answer (3+ real words), and only about half the time: a "जी…" after every
        # short "हाँ" sounds mechanical
        if not choices or (not force and (len(self._real_words()) < 3 or random.random() < 0.5)):
            return
        text = random.choice(choices)
        pcm = self.fillers[text]
        self.filler_played = self.last_filler = text
        self.agent_text_now = text
        start = max(self.now(), self.play_end)
        m.ack_ms = round((start - self.last_voice) * 1000)
        self.agent_segments.append([start, start + len(pcm) / 2 / settings.tts_sample_rate])
        self.rec.add_agent(start, pcm, settings.tts_sample_rate)
        self.play_end = self.agent_segments[-1][1]
        await self._begin_seg("filler")
        await self._send_audio(self.gen, pcm)

    async def _abuse_reply(self):
        if self.abuse_strikes == 1:
            await self._speak("देखिए, मैं आपकी मदद करना चाहती हूँ, पर ऐसी भाषा में बात नहीं हो पाएगी। क्या हम काम की बात करें?", None)
        else:
            await self._speak("माफ़ कीजिए, मैं ये कॉल यहीं खत्म कर रही हूँ। आपका दिन शुभ हो, नमस्ते।", None)
            self.pending_tags = ["END_CALL"]

    async def _goodbye(self):
        await self._event("caller_ended")
        await self._speak("जी, बिल्कुल। समय देने के लिए धन्यवाद, नमस्ते।", None)
        self.pending_tags = ["END_CALL"]

    async def _speak(self, text: str, metrics: TurnMetrics | None):
        """Speak fixed text (the opening line), still streamed and interruptible."""
        if self.voice_needs_sentences:
            text = spoken_hindi(text)
        self.agent_text_now = text
        self.tts_stream = await self.tts.new_stream(self.pb.voice_id, "hi")
        self.tts_stream.first_push = time.monotonic()
        await self.tts_stream.push_text(text)
        await self.tts_stream.end_text()
        await self._pump_audio(self.tts_stream, metrics, None)
        self.history.append({"role": "assistant", "content": text})
        self.transcript.append(TranscriptEntry("assistant", text, self.play_start or 0, self.play_end))
        await self.send_json({"type": "agent_text", "text": text, "interrupted": False})

    async def _pump_audio(self, stream, m: TurnMetrics | None, t_last_voice: float | None):
        first, gen = True, self.gen
        async for chunk in stream.audio():
            if gen != self.gen:
                return                                   # interrupted: not one more chunk of this reply
            now = self.now()
            if first:
                first = False
                self.seg_now = await self._begin_seg("reply" if m is not None else "line", m, t_last_voice)
                self.play_start = max(now, self.play_end)
                self.play_end = self.play_start
                self.agent_segments.append([self.play_start, self.play_start])
                if m is not None:
                    m.tts_ttfb_ms = round((time.monotonic() - getattr(stream, "first_push", time.monotonic())) * 1000)
                    if t_last_voice is not None:
                        m.voice_to_voice_ms = m.first_audio_ms = round((self.now() - t_last_voice) * 1000)
                self.false_pauses = 0
                await self._set_state("speaking")
            if not await self._send_audio(gen, chunk):
                return
            dur = len(chunk) / 2 / settings.tts_sample_rate
            self.rec.add_agent(self.play_end, chunk, settings.tts_sample_rate)
            self.play_end += dur
            self.agent_segments[-1][1] = self.play_end

    async def _on_reply_played(self):
        # a 1-2 word "haan/hmm" said while the agent spoke is a backchannel, not a new turn
        self.undo_used = False
        last_q = next((m["content"] for m in reversed(self.history) if m["role"] == "assistant"), "").rstrip().endswith("?")
        answered_question = (last_q and self.turn_start is not None and self.turn_start >= self.play_end - 1.5
                             and not self._is_echo())
        if self._turn_text() and not self._real_words() and not answered_question:
            # only "haan/hmm" mid-sentence or an echo of our own voice. But "हां" over the END of a question is
            # the answer: people reply as soon as they hear the question, slightly before our audio ends.
            self._clear_turn()
        self.agent_text_now = ""
        self.turn_held = bool(self._turn_text())
        await self._set_state("listening")
        tags, self.pending_tags = self.pending_tags, []
        for tag in tags:
            await self._event(tag.lower())
        last_said = next((m["content"] for m in reversed(self.history) if m["role"] == "assistant"), "")
        ending = call_ending_tags(last_said, tags)
        if ending:
            if self.pb.id == "trainer":
                self.pb.slots["outcome"] = {"MEETING_BOOKED": "meeting_booked", "FOLLOW_UP": "follow_up"}.get(ending[0], "hung_up")
                await self.send_json({"type": "slots", "slots": self.pb.slots})
            await self.send_json({"type": "agent_hangup", "reason": ending[0].lower()})

    # ------------------------------------------------------------------ barge-in
    async def _interrupt(self, reason: str):
        """Barge-in, in the order that matters: (1) a new audio generation, so nothing more of this reply can be sent;
        (2) cancel the LLM and TTS streams; (3) tell the client to drop everything queued; (4) keep in history only
        what the caller actually HEARD (from the client's playout report when there is one)."""
        was = self.state
        self.gen += 1
        reply_done = self.reply_task is not None and self.reply_task.done()   # full text already recorded
        if self.reply_task and not self.reply_task.done():
            self.reply_task.cancel()
        if self.tts_stream:
            await self.tts_stream.cancel()
        await self.send_json({"type": "clear", "gen": self.gen})        # client drops queued audio instantly
        stopped_at = self.paused_at if self.paused_at is not None else self.now()   # audio stopped at the pause
        self.paused_at = None
        reopen = reason == "premature_endpoint"
        if was == "speaking" and not reopen:
            played = self._played_s(self.seg_now, stopped_at)
            heard = self.tts_stream.spoken_text_until(played) if self.tts_stream else ""
            if self.seg_now in self.playout:
                self.playout[self.seg_now]["cut"] = True
            # the model must only remember what the caller actually HEARD
            if reply_done and self.history and self.history[-1]["role"] == "assistant" and self.transcript \
                    and self.transcript[-1].role == "assistant":
                # the reply had already been recorded in full (audio still playing): cut it back, don't duplicate
                self.history[-1]["content"] = (heard + " —").strip()
                self.transcript[-1].text, self.transcript[-1].interrupted = heard, True
                self.transcript[-1].t_end = self.now()
                await self.send_json({"type": "agent_text", "text": heard, "interrupted": True, "replace": True})
            else:
                self.history.append({"role": "assistant", "content": (heard + " —").strip()})
                self.transcript.append(TranscriptEntry("assistant", heard, self.play_start or 0, self.now(), interrupted=True))
                await self.send_json({"type": "agent_text", "text": heard, "interrupted": True})
            if self.seg_now in self.playout:
                self.playout[self.seg_now]["entry"] = (len(self.history) - 1, self.transcript[-1], self.tts_stream)
            if self.agent_segments:
                self.agent_segments[-1][1] = self.now()
            if self.metrics:
                self.metrics[-1].interrupted = True
        elif was == "thinking" or (was == "speaking" and reopen):
            # the turn was committed too early: drop the reply the caller barely heard (if it was already recorded)
            # and restore the caller's words, so the continuation is appended to the SAME turn
            if reply_done and self.history and self.history[-1]["role"] == "assistant":
                self.history.pop()
                if self.transcript and self.transcript[-1].role == "assistant":
                    self.transcript.pop()
                await self.send_json({"type": "agent_retract"})
            if self.agent_segments and was == "speaking":
                self.agent_segments[-1][1] = self.now()
            if self.history and self.history[-1]["role"] == "user":
                self.committed_until = self.prev_committed_until
                prev = self.history.pop()["content"]
                if getattr(self, "lead_before", None) and self.pb.lead is not None:
                    self.pb.lead, self.pb.slots = self.lead_before   # the merged turn is applied once, as a whole
                    self.lead_before = None
                entry = self.transcript.pop() if self.transcript and self.transcript[-1].role == "user" else None
                self.finals.insert(0, prev)
                self.final_confs.insert(0, 1.0)
                self.final_words = list(entry.words if entry else []) + self.final_words   # dedupes the STT's re-sends
                if entry and (self.turn_start is None or entry.t_start < self.turn_start):
                    self.turn_start = entry.t_start
                if self.metrics:
                    self.metrics.pop()
                await self.send_json({"type": "user_retract"})
        self.play_end = self.now()
        self.pending_tags = []
        self.agent_text_now = ""
        detail = {}
        if was == "speaking" and self.user_segments:
            # caller's voice onset -> our audio stopped (pause or clear): the barge-in latency the caller feels
            detail["stop_ms"] = max(0, round((stopped_at - self.user_segments[-1][0]) * 1000))
        await self._event(reason, **detail)
        await self._set_state("listening")

    def _played_s(self, seg: int | None, at: float) -> float:
        """How much of segment `seg` the caller has heard by call-time `at`. The client's playout report is the
        truth (network delay, its jitter buffer, a pause); the server's own send-time clock is the fallback."""
        est = max(0.0, at - (self.play_start or at))
        p = self.playout.get(seg) if seg is not None else None
        if not p or p.get("rep_t") is None or at - p["rep_t"] > 1.0:
            return est
        heard = p["played_ms"] / 1000
        if p.get("state") == "playing":
            heard += max(0.0, at - p["rep_t"])
        return max(0.0, heard)

    async def on_client_msg(self, d: dict):
        """Client -> server control messages (everything except audio and "end")."""
        t = d.get("type")
        if t == "ping":
            await self.send_json({"type": "pong", "c": d.get("c")})
        elif t == "playout":
            await self._on_playout(d)

    async def _on_playout(self, d: dict):
        """{"type": "playout", "seg", "gen", "played_ms", "state": playing|paused|done|cleared, "audible_in_ms"?,
        "rtt_ms"?}: what the caller's speaker actually played of a segment."""
        p = self.playout.get(d.get("seg"))
        if p is None:
            return
        now = self.now()
        if d.get("rtt_ms") is not None:
            self.rtt_s = max(0.0, float(d["rtt_ms"]) / 1000)
        one_way = (self.rtt_s or 0.0) / 2
        p["played_ms"], p["state"], p["rep_t"] = float(d.get("played_ms") or 0), d.get("state"), now - one_way
        if d.get("audible_in_ms") is not None and p.get("audible_t") is None:
            p["audible_t"] = now - one_way + float(d["audible_in_ms"]) / 1000
            m, tlv = p.get("m"), p.get("t_last_voice")
            if m is not None and tlv is not None:
                m.client_v2v_ms = round((p["audible_t"] - tlv) * 1000)
        if d.get("state") == "cleared" and p.get("entry"):
            # exact correction of what was heard: the interruption used the best estimate at that moment
            idx, entry, stream = p.pop("entry")
            heard = stream.spoken_text_until(p["played_ms"] / 1000) if stream else entry.text
            if heard != entry.text and abs(len(heard) - len(entry.text)) >= 4:
                entry.text = heard
                if 0 <= idx < len(self.history) and self.history[idx]["role"] == "assistant":
                    self.history[idx]["content"] = (heard + " —").strip()
                await self.send_json({"type": "agent_text", "text": heard, "interrupted": True, "replace": True})

    async def _begin_seg(self, kind: str, m: TurnMetrics | None = None, t_last_voice: float | None = None) -> int:
        self.seg += 1
        self.playout[self.seg] = {"kind": kind, "gen": self.gen, "sent_t": self.now(), "m": m, "t_last_voice": t_last_voice,
                                  "played_ms": 0.0, "rep_t": None, "state": None}
        if len(self.playout) > 200:
            for k in sorted(self.playout)[:-100]:
                self.playout.pop(k, None)
        await self.send_json({"type": "seg", "gen": self.gen, "seg": self.seg, "kind": kind})
        return self.seg

    async def _send_audio(self, gen: int, pcm: bytes) -> bool:
        """The ONLY way audio leaves the session: refused if an interruption has started a new generation since."""
        if gen != self.gen:
            return False
        await self.send_audio_out(pcm)
        return True

    # ------------------------------------------------------------------ persistence
    def to_record(self) -> dict:
        return {
            "call_id": self.id, "mode": self.pb.id, "title": self.pb.title, "ai_role": self.pb.ai_role,
            "source": getattr(self, "source", "live"),
            "context": self.pb.context, "slots": self.pb.slots, "duration_s": round(self.now(), 2),
            "transcript": [e.__dict__ for e in self.transcript],
            "metrics": [m.__dict__ for m in self.metrics], "events": self.events,
            "user_segments": self.user_segments, "agent_segments": self.agent_segments,
            "near_field": {"user_level_rms": round(self.user_level or 0), "dropped_background_words": self.dropped_bg_words},
            "speculation": {"started": self.spec_started, "used": self.spec_hits},
            "config_variant": self.config_variant, "plan": self.pb.plan, "experiment": self.experiment,
            "providers": {"stt": settings.stt_provider, "llm": getattr(self.llm, "name", "?"),
                          "tts": settings.tts_provider},
        }

    def finalize(self) -> tuple[dict, bytes]:
        """The redacted call record and the stereo recording, for whoever stores them (the call worker puts them
        in the blob store)."""
        rec = redact_record(self.to_record())          # PII never leaves the session in clear text
        rec["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        rec["audio"] = f"{self.id}.wav"
        return rec, self.rec.to_wav_bytes()

    def save(self) -> dict:
        """Writes both to settings.calls_dir (scripts, the gym and tests that run a session without the platform)."""
        settings.calls_dir.mkdir(parents=True, exist_ok=True)
        rec, wav = self.finalize()
        (settings.calls_dir / rec["audio"]).write_bytes(wav)
        (settings.calls_dir / f"{self.id}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
        return rec
