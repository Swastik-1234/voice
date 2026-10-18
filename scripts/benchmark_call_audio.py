"""Benchmark turn-taking from a call RECORDING, for any voice agent (ours, Vapi, a human call).

Input: a stereo recording with the caller on one channel and the agent on the other (Vapi's dashboard offers
stereo recordings; ours are data/calls/<id>.wav with L = caller, R = agent). Mono files can't be separated.
Silero VAD on each channel -> speech segments -> the numbers a caller actually feels:
  response gap      caller stops -> agent starts (p50/p90)
  stop-on-interrupt caller starts talking over the agent -> agent goes silent
  agent pauses      silences > 150 ms inside an agent turn (choppiness)
  talk share, overlaps
usage: python scripts/benchmark_call_audio.py rec.wav [--agent-channel 1] [--label vapi]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from app.pipeline.vad import SileroVAD  # noqa: E402

SR = 16000


def load(path: str) -> np.ndarray:
    """WAV/MP3/FLAC -> float32 [channels, samples] at 16 kHz (miniaudio decodes and resamples)."""
    import miniaudio
    info = miniaudio.get_file_info(path)
    if info.nchannels < 2:
        raise SystemExit("mono recording: caller and agent can't be separated; download the stereo version")
    d = miniaudio.decode_file(path, output_format=miniaudio.SampleFormat.FLOAT32, nchannels=2, sample_rate=SR)
    return np.asarray(d.samples, dtype=np.float32).reshape(-1, 2).T


def segments(ch: np.ndarray, gap_merge=0.15) -> list[list[float]]:
    vad = SileroVAD()
    pcm = (np.clip(ch, -1, 1) * 32767).astype(np.int16).tobytes()
    probs = vad.process(pcm)
    segs, cur = [], None
    for k, p in enumerate(probs):
        t = k * 0.032
        if p >= 0.5:
            cur = [t, t + 0.032] if cur is None else [cur[0], t + 0.032]
        elif cur is not None:
            segs.append(cur)
            cur = None
    if cur:
        segs.append(cur)
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < gap_merge:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [s for s in merged if s[1] - s[0] >= 0.1]


def turns(segs: list[list[float]], gap=0.9) -> list[list[float]]:
    out = []
    for s in segs:
        if out and s[0] - out[-1][1] < gap:
            out[-1][1] = s[1]
        else:
            out.append(list(s))
    return out


def main(a):
    x = load(a.wav)
    agent, caller = x[a.agent_channel], x[1 - a.agent_channel]
    A, C = segments(agent), segments(caller)
    AT, CT = turns(A), turns(C)
    gaps = []
    for c0, c1 in CT:                                   # caller turn ends -> next agent start
        nxt = [a0 for a0, _ in A if a0 >= c1 - 0.05]
        if nxt and nxt[0] - c1 < 6:
            gaps.append(nxt[0] - c1)
    stops = []
    for c0, c1 in C:                                    # caller starts while the agent is talking
        live = [s for s in A if s[0] < c0 < s[1]]
        if live and c1 - c0 > 0.3:
            stops.append(live[0][1] - c0)               # how long the agent kept talking
    pauses = []
    for t0, t1 in AT:
        inner = [s for s in A if t0 <= s[0] and s[1] <= t1]
        pauses += [b[0] - a_[1] for a_, b in zip(inner, inner[1:]) if b[0] - a_[1] > 0.15]
    pct = lambda v, q: round(float(np.percentile(v, q)), 2) if v else None
    talk_a, talk_c = sum(e - s for s, e in A), sum(e - s for s, e in C)
    res = {"label": a.label, "duration_s": round(x.shape[1] / SR, 1), "caller_turns": len(CT), "agent_turns": len(AT),
           "response_gap_p50_s": pct(gaps, 50), "response_gap_p90_s": pct(gaps, 90),
           "stop_on_interrupt_p50_s": pct(stops, 50), "interruptions": len(stops),
           "agent_pause_p50_ms": pct([p * 1000 for p in pauses], 50), "agent_pause_p90_ms": pct([p * 1000 for p in pauses], 90),
           "agent_talk_share": round(talk_a / (talk_a + talk_c), 2) if talk_a + talk_c else None}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--agent-channel", type=int, default=1)
    ap.add_argument("--label", default="")
    main(ap.parse_args())
