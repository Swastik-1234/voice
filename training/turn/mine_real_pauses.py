"""Mine REAL "paused, then continued" moments from real speech (e.g. Gram Vaani phone calls, OpenSLR 118).

v3 learned holding from fragments we generated. Here the labels come from what real speakers DID: every gap of
>= MIN_GAP s between two words of one utterance, followed by more speech, is a real mid-thought pause, so the words
before it are a real HOLDING/MID example; the whole utterance is a real DONE example. The pause lengths, grouped by
what came right before (filler, connector, number, other), calibrate how long the agent should wait.

Words come from our Whisper with word timestamps (what the live pipeline would see), not the human transcript, so
the fragments look like live STT output.
usage: python -m training.turn.mine_real_pauses data/external/gramvaani/<dir with audio> [--limit 400]
       -> data/turn/real_pauses.jsonl  + printed pause statistics
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from app.pipeline import hesitation as H  # noqa: E402
from app.config import settings  # noqa: E402

MIN_GAP = 0.35          # seconds of silence between two words = a pause
SR = 16000


def load_audio(p: Path) -> np.ndarray | None:
    try:
        import miniaudio
        d = miniaudio.decode_file(str(p), output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1, sample_rate=SR)
        return np.asarray(d.samples, dtype=np.float32)
    except Exception:
        return None


_VAD = None


def vad_gaps(x: np.ndarray) -> list[tuple[float, float]]:
    """Silences >= MIN_GAP between speech runs, from Silero VAD (32 ms frames)."""
    global _VAD
    from app.pipeline.vad import SileroVAD
    _VAD = _VAD or SileroVAD()
    _VAD.reset()                                  # a fresh recording: no state carried over from the last one
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    probs = _VAD.process(pcm)
    speech = [p >= 0.5 for p in probs]
    gaps, start = [], None
    for k, sp in enumerate(speech):
        t = k * 0.032
        if not sp and start is None:
            start = t
        elif sp and start is not None:
            if t - start >= MIN_GAP and start > 0:
                gaps.append((start, t))
            start = None
    return gaps


def kind_before(words: list[str]) -> str:
    last = " ".join(words[-2:])
    if H.ends_with(last, H.SOUNDS + H.FILLERS):
        return "filler"
    if H.ends_with(last, H.CONNECTORS + H.TRAILING):
        return "connector"
    if H.ends_with(last, H.POSTPOSITIONS):
        return "postposition"
    if words and any(ch.isdigit() for ch in words[-1]):
        return "number"
    return "other"


def main(a):
    import mlx_whisper
    files = sorted(p for p in Path(a.src).rglob("*") if p.suffix.lower() in (".mp3", ".wav", ".flac"))[: a.limit]
    rows, gaps = [], defaultdict(list)
    n_utt = 0
    for i, f in enumerate(files):
        x = load_audio(f)
        if x is None or len(x) < SR:
            continue
        r = mlx_whisper.transcribe(x, path_or_hf_repo=settings.whisper_local_model, language="hi", word_timestamps=True,
                                   condition_on_previous_text=False, temperature=0.0)
        ws = [w for s in r.get("segments", []) for w in s.get("words", []) if w.get("word", "").strip()]
        if len(ws) < 3:
            continue
        n_utt += 1
        toks = [w["word"].strip() for w in ws]
        rows.append({"ctx": "", "text": " ".join(toks), "label": 1, "src": f.name, "kind": "utterance_end"})
        # pauses from the AUDIO (Silero VAD): Whisper stretches word timings over silences and hides most pauses
        for g0, g1 in vad_gaps(x):
            if g0 < ws[0]["end"] or g1 > ws[-1]["start"]:
                continue                                      # only pauses between words of this utterance
            j = max((k for k, w in enumerate(ws) if w["end"] <= g0 + 0.25), default=None)
            if j is None or j >= len(ws) - 1:
                continue
            gap = g1 - g0
            if gap >= MIN_GAP:
                before = toks[: j + 1]
                k = kind_before(before)
                gaps[k].append(gap)
                rows.append({"ctx": "", "text": " ".join(before), "label": 2 if k in ("filler", "connector") else 0,
                             "src": f.name, "kind": k, "gap_s": round(gap, 2)})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(files)} files, {n_utt} utterances, {sum(map(len, gaps.values()))} pauses", flush=True)
    out = Path("data/turn/real_pauses.jsonl")
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print(f"\n{n_utt} utterances -> {len(rows)} rows -> {out}")
    print("real mid-utterance pauses (s), by what came right before:")
    for k, v in sorted(gaps.items(), key=lambda kv: -len(kv[1])):
        q = np.percentile(v, [50, 90, 99]).round(2) if v else []
        print(f"  {k:13s} n={len(v):5d}  p50 {q[0]:.2f}  p90 {q[1]:.2f}  p99 {q[2]:.2f}  max {max(v):.2f}")
    allg = [g for v in gaps.values() for g in v]
    if allg:
        print(f"  ALL           n={len(allg):5d}  p50 {statistics.median(allg):.2f}  p90 {np.percentile(allg, 90):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--limit", type=int, default=400)
    main(ap.parse_args())
