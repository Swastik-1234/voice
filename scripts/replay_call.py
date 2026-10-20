"""Replay a recorded call's caller channel through the live pipeline, in real time, and log every state change.

Turn-taking bugs only show up with real audio and real provider timing. This feeds the left (caller mic)
channel of a saved call into a fresh CallSession with the configured STT/LLM/TTS and prints a timeline:
state changes, committed turns, agent replies, and per-turn latency.

usage: python scripts/replay_call.py data/calls/<id>.wav [--seconds 60]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, ".")
from app.agent.playbooks import make_playbook  # noqa: E402
from app.pipeline.session import CallSession  # noqa: E402
from app.providers import make_llm, make_state_llm, make_stt_factory, make_tts  # noqa: E402


async def main(a):
    rec = json.load(open(a.wav.replace(".wav", ".json")))
    pb = make_playbook(rec["mode"], rec.get("context") or None)
    x, sr = sf.read(a.wav, dtype="int16")
    mic = x[:, 0] if x.ndim == 2 else x
    assert sr == 16000
    t0 = time.monotonic()
    agent_audio = [0.0]

    def ts():
        return f"{time.monotonic() - t0:6.2f}"

    async def send_json(d):
        k = d.get("type")
        if k in ("state", "user_final", "agent_text", "event", "metrics", "user_retract", "clear"):
            body = {kk: v for kk, v in d.items() if kk != "type"}
            print(ts(), k.ljust(11), json.dumps(body, ensure_ascii=False)[:150], flush=True)

    async def send_audio(b):
        agent_audio[0] += len(b) / 2 / 24000

    if a.fake_tts:                      # measure turn-taking/LLM timing only: instant voice, no TTS credit
        from tests.fakes import FakeTTS
        tts = FakeTTS()
    else:
        tts = make_tts()
    s = CallSession(pb, make_stt_factory(), tts, make_llm(), send_json, send_audio, state_llm=make_state_llm())
    s.source = "simulator"
    await s.start()
    n = 512
    end = min(len(mic), int(a.seconds * sr))
    for i in range(0, end, n):
        target = t0 + (i + n) / sr
        await asyncio.sleep(max(0, target - time.monotonic()))
        await s.on_audio(mic[i:i + n].tobytes())
    await asyncio.sleep(3)
    await s.stop()
    await tts.close()
    print("\nturn metrics:")
    for m in s.metrics:
        print("  ", m.__dict__)
    ok = [m for m in s.metrics if not m.overlap]
    med = lambda v: sorted(v)[len(v) // 2] if v else None
    print(f"\nSUMMARY turns={len(ok)} drafts started={s.spec_started} reused={s.spec_hits} "
          f"endpoint p50={med([m.endpoint_ms for m in ok])} llm_ttft p50={med([m.llm_ttft_ms for m in ok])} "
          f"(reused turns ttft: {[m.llm_ttft_ms for m in ok if m.speculative]})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fake-tts", action="store_true")
    asyncio.run(main(ap.parse_args()))
