"""Records both sides of the call on one timeline -> stereo WAV (L = caller, R = agent).

The recording feeds the post-call audit (re-transcription by a second STT) and the speech
analytics (talk ratio, pace, interruptions), and later becomes training data for Whisper.
"""
from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np

SR = 16000


class Recorder:
    def __init__(self):
        self.user_chunks: list[tuple[float, np.ndarray]] = []    # (start_seconds, 16 kHz int16)
        self.agent_chunks: list[tuple[float, np.ndarray]] = []   # (start_seconds, 16 kHz int16)

    def add_user(self, arrived_s: float, pcm16: bytes):
        x = np.frombuffer(pcm16, np.int16)
        self.user_chunks.append((max(0.0, arrived_s - len(x) / SR), x))

    def add_agent(self, start_s: float, pcm16: bytes, src_rate: int):
        x = np.frombuffer(pcm16, np.int16).astype(np.float32)
        n = int(len(x) * SR / src_rate)
        if n == 0:
            return
        y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)
        self.agent_chunks.append((start_s, y))

    def to_wav_bytes(self) -> bytes:
        end = max([1] + [int(s * SR) + len(a) for s, a in self.user_chunks + self.agent_chunks])
        left, right = np.zeros(end, np.int16), np.zeros(end, np.int16)
        for track, chunks in ((left, self.user_chunks), (right, self.agent_chunks)):
            for s, a in chunks:
                i = int(s * SR)
                track[i:i + len(a)] = a[: max(0, end - i)]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(np.stack([left, right], axis=1).tobytes())
        return buf.getvalue()

    def save(self, path: Path) -> Path:
        path.write_bytes(self.to_wav_bytes())
        return path
