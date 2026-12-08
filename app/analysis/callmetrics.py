"""The agent's scoreboard: one fixed set of metrics, computed the same way for every call, with explicit targets.

Every change (prompt, model, turn-taking setting, provider, transport) is judged on these numbers, per channel
(web | phone) and per agent version, never on feel. Inputs are the saved call record (per-turn stage trace,
events, segments) and, when the call has been scored, its scorecard. No LLM is involved: the numbers are exact.

Latency definitions (ms after the caller's last voice):
  at_ear   reply audible at the caller: browser playout report, or the phone line's mark echo (RTT-corrected).
           Calls without playout reports fall back to `sent` and are flagged as estimated.
  sent     first reply audio left the server
  stages   five DISJOINT parts of one reply that add up to its latency (the console uses the same split):
           endpoint (silence waited before deciding), stt (finalize: decided -> committed with the final words),
           llm (commit -> first token), tts (first token -> first audio sent: first clause + voice), net (sent -> at ear)
"""
from __future__ import annotations

import statistics

# target, direction ("max": lower is better; "min": higher is better), unit
TARGETS: dict[str, tuple[float, str, str]] = {
    "v2v_p50_ms": (800, "max", "ms"),
    "v2v_p95_ms": (1500, "max", "ms"),
    "cut_in_rate": (0.03, "max", "%"),
    "barge_stop_p50_ms": (300, "max", "ms"),
    "fallback_rate": (0.05, "max", "%"),
    "silent_call_rate": (0.0, "max", "%"),
    "error_rate": (0.0, "max", "%"),
    "agent_talk_share": (0.55, "max", "%"),
    "entity_accuracy": (0.97, "min", "%"),
    "judge_mean": (80, "min", ""),
}
STAGES = ("endpoint", "stt", "llm", "tts", "net")


def pct(xs: list[float], q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def channel(rec: dict) -> str:
    """phone | webrtc (browser over LiveKit) | web (browser over WebSocket) | simulator."""
    s = rec.get("source") or "live"
    if s == "phone" or s == "simulator":
        return s
    return "webrtc" if rec.get("transport") == "livekit" else "web"


def _span(segs) -> float:
    return sum(max(0.0, b - a) for a, b in (segs or []) if a is not None and b is not None)


def turn_stages(m: dict) -> dict:
    """Where one turn's time went: disjoint stages that add up to the reply latency (ms; None when not traced).
    The old split counted the STT twice (endpoint = commit_ms already contains the final transcript's wait)."""
    def d(a, b):
        return max(0, round(m[b] - m[a])) if m.get(a) is not None and m.get(b) is not None else None
    commit = m.get("commit_ms")
    # endpoint_ms can exceed commit_ms when the VAD kept firing on noise and the turn ended because the words stopped
    # changing (commit_ms counts from that noise): the silence part is never more than the whole decision
    silence = min(m["endpoint_ms"], commit) if m.get("endpoint_ms") is not None and commit is not None else commit
    return {"endpoint": None if silence is None else max(0, round(silence)),
            "stt": max(0, round(commit - silence)) if commit is not None and silence is not None and
            m.get("endpoint_ms") is not None else None,
            "llm": d("commit_ms", "first_token_ms"), "tts": d("first_token_ms", "first_audio_ms"),
            "net": d("first_audio_ms", "client_v2v_ms")}


def call_metrics(rec: dict, card: dict | None = None) -> dict:
    turns = [m for m in rec.get("metrics") or [] if not m.get("overlap")]
    sent = [m.get("first_audio_ms") or m.get("voice_to_voice_ms") for m in turns
            if (m.get("first_audio_ms") or m.get("voice_to_voice_ms"))]
    at_ear = [m["client_v2v_ms"] for m in turns if m.get("client_v2v_ms") is not None]
    # per turn: heard at the ear when the line reported it, else when it was sent (an under-estimate)
    v2v = [m["client_v2v_ms"] if m.get("client_v2v_ms") is not None else (m.get("first_audio_ms") or m.get("voice_to_voice_ms"))
           for m in turns if m.get("client_v2v_ms") is not None or m.get("first_audio_ms") or m.get("voice_to_voice_ms")]
    ev = rec.get("events") or []
    kinds = [e.get("kind") for e in ev]
    user_turns = sum(e.get("role") == "user" for e in rec.get("transcript") or [])
    agent_s, user_s = _span(rec.get("agent_segments")), _span(rec.get("user_segments"))
    stages = [turn_stages(m) for m in turns]
    # the judge scores the AI only when the AI is the agent (in practice calls it scores the human trainee)
    judge = ((card or {}).get("judge") or {}) if (card or {}).get("ai_role", rec.get("ai_role")) == "agent" else {}
    out = {
        "call_id": rec.get("call_id"), "created_at": rec.get("created_at"), "channel": channel(rec),
        "transport": rec.get("transport") or ("websocket" if channel(rec) == "web" else None),
        "mode": rec.get("mode"), "agent_id": rec.get("agent_id"), "agent_version": rec.get("agent_version"),
        "duration_s": rec.get("duration_s"), "user_turns": user_turns, "reply_turns": len(turns),
        "v2v_measured": len(at_ear), "v2v": v2v,         # per-turn, for pooling across calls
        "v2v_p50_ms": pct(v2v, 0.5), "v2v_p95_ms": pct(v2v, 0.95),
        "sent_p50_ms": pct(sent, 0.5),
        "stages": {k: [s[k] for s in stages if s[k] is not None] for k in STAGES},
        "barge_ins": kinds.count("barge_in"),
        "barge_stop_ms": [e["stop_ms"] for e in ev if e.get("kind") == "barge_in" and e.get("stop_ms") is not None],
        "cut_ins": kinds.count("premature_endpoint"),
        "fallbacks": kinds.count("llm_fallback"), "latency_guards": kinds.count("latency_guard"),
        "errors": kinds.count("error"), "holds": kinds.count("hold_floor"),
        "agent_talk_share": round(agent_s / (agent_s + user_s), 3) if agent_s + user_s > 0 else None,
        "silent": (rec.get("duration_s") or 0) > 8 and agent_s < 0.5,
        "judge": judge.get("overall"), "outcome": judge.get("outcome"),
        "qualified": (judge.get("outcome") == "qualified") if judge else None,
        "providers": rec.get("providers"),
    }
    return out


def _status(name: str, value) -> str | None:
    if value is None or name not in TARGETS:
        return None
    t, way, _ = TARGETS[name]
    ok = value <= t if way == "max" else value >= t
    return "pass" if ok else "fail"


def summarize(calls: list[dict], gold: dict | None = None) -> dict:
    """Pool per-call metrics into the scoreboard. Latency percentiles pool TURNS (not per-call medians)."""
    n = len(calls)
    if not n:
        return {"calls": 0, "metrics": {}}
    v2v = [x for c in calls for x in c["v2v"]]
    measured = sum(c["v2v_measured"] for c in calls)
    user_turns = sum(c["user_turns"] for c in calls) or 1
    replies = sum(c["reply_turns"] for c in calls) or 1
    stops = [x for c in calls for x in c["barge_stop_ms"]]
    talk = [c["agent_talk_share"] for c in calls if c["agent_talk_share"] is not None]
    judged = [c["judge"] for c in calls if isinstance(c["judge"], (int, float))]
    vals = {
        "v2v_p50_ms": pct(v2v, 0.5), "v2v_p95_ms": pct(v2v, 0.95),
        "cut_in_rate": round(sum(c["cut_ins"] for c in calls) / user_turns, 3),
        "barge_stop_p50_ms": pct(stops, 0.5),
        "fallback_rate": round(sum(c["fallbacks"] for c in calls) / replies, 3),
        "silent_call_rate": round(sum(c["silent"] for c in calls) / n, 3),
        "error_rate": round(sum(c["errors"] > 0 for c in calls) / n, 3),
        "agent_talk_share": round(statistics.median(talk), 3) if talk else None,
        "entity_accuracy": (gold or {}).get("entity_accuracy"),
        "judge_mean": round(statistics.mean(judged), 1) if judged else None,
    }
    metrics = {k: {"value": v, "target": TARGETS[k][0], "dir": TARGETS[k][1], "unit": TARGETS[k][2],
                   "status": _status(k, v)} for k, v in vals.items()}
    # share of turns whose latency was measured at the ear (the rest are server-side, i.e. optimistic)
    metrics["v2v_p50_ms"]["measured_share"] = metrics["v2v_p95_ms"]["measured_share"] = round(measured / max(1, len(v2v)), 2)
    stage_rows = {}
    for k in STAGES:
        xs = [x for c in calls for x in c["stages"][k]]
        stage_rows[k] = {"p50": pct(xs, 0.5), "p95": pct(xs, 0.95), "n": len(xs)}
    return {"calls": n, "turns": replies, "measured_turns": measured, "metrics": metrics, "stages": stage_rows,
            "barge_ins": sum(c["barge_ins"] for c in calls), "qualified": sum(bool(c["qualified"]) for c in calls)}
