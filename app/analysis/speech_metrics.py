"""Objective speech analytics from the call timeline - no LLM involved, so these numbers are exact.

Talk/listen ratio, pace (WPM), filler words, longest monologue, barge-ins, response latency.
Top reps typically talk ~40-55% of the call and ask more questions; long monologues kill phone sales.
"""
from __future__ import annotations

import re

FILLERS = ["umm", "um", "uh", "uhh", "hmm", "matlab", "basically", "actually", "you know", "like",
           "मतलब", "अच्छा तो", "वो क्या है", "kya hai na", "dekhiye na"]


QWORDS = {"kya", "kitna", "kitne", "kitni", "kaise", "kab", "kaun", "kaunsa", "kahan", "kyun", "kyon", "क्या", "कितना",
          "कितने", "कितनी", "कैसे", "कब", "कौन", "कौनसा", "कहाँ", "कहां", "क्यों", "what", "how", "when", "which", "why", "who",
          "where"}


def count_questions(text: str) -> int:
    """Questions in a turn: sentences ending in "?" or containing a question word (live STT often drops the "?"
    on Hindi questions: "aapko kitni enquiries aati hain")."""
    n = 0
    for s in re.split(r"(?<=[?.!।])\s+", text.strip()):
        words = set(re.findall(r"[\wऀ-ॿ]+", s.lower()))
        if s.rstrip().endswith("?") or words & QWORDS:
            n += 1
    return n


def _merge(segs: list[list[float]], gap: float = 1.0) -> list[list[float]]:
    out: list[list[float]] = []
    for s, e in sorted(segs):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def compute(record: dict) -> dict:
    user_segs = record.get("user_segments", [])
    agent_segs = record.get("agent_segments", [])
    u_time = sum(e - s for s, e in user_segs)
    a_time = sum(e - s for s, e in agent_segs)
    user_text = " ".join(t["text"] for t in record["transcript"] if t["role"] == "user")
    words = re.findall(r"[\wऀ-ॿ']+", user_text.lower())
    low = " " + " ".join(words) + " "
    fillers = {f: low.count(f" {f} ") for f in FILLERS if low.count(f" {f} ")}
    questions = sum(count_questions(t["text"]) for t in record["transcript"] if t["role"] == "user")
    merged = _merge(user_segs)
    longest = max((e - s for s, e in merged), default=0)

    # how quickly the human responds after the AI stops talking
    gaps = []
    for _, a_end in agent_segs:
        nxt = [s for s, _ in user_segs if s >= a_end]
        if nxt and nxt[0] - a_end < 10:
            gaps.append(nxt[0] - a_end)

    lat = [m["voice_to_voice_ms"] for m in record.get("metrics", [])
           if m.get("voice_to_voice_ms") and not m.get("overlap")]
    lat.sort()
    pct = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None

    return {
        "human_talk_s": round(u_time, 1), "ai_talk_s": round(a_time, 1),
        "human_talk_ratio": round(u_time / (u_time + a_time), 2) if (u_time + a_time) else None,
        "human_wpm": round(len(words) / (u_time / 60)) if u_time > 5 else None,
        "filler_words": fillers, "filler_count": sum(fillers.values()),
        "human_questions": questions,
        "longest_monologue_s": round(longest, 1),
        "barge_ins": sum(1 for e in record.get("events", []) if e["kind"] == "barge_in"),
        "avg_human_response_gap_s": round(sum(gaps) / len(gaps), 2) if gaps else None,
        "agent_latency_p50_ms": pct(0.5), "agent_latency_p95_ms": pct(0.95),
        "turns": len(record["transcript"]),
    }
