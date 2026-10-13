"""Records both sides of the call on one timeline -> stereo WAV (L = caller, R = agent).

The recording feeds the post-call audit (re-transcription by a second STT) and the speech
analytics (talk ratio, pace, interruptions), and later becomes training data for Whisper.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 16000


class Recorder:
    def __init__(self):
        self.user: list[bytes] = []
        self.user_offset = 0.0     # call-time (s) of the first mic sample
        self.agent_chunks: list[tuple[float, np.ndarray]] = []   # (start_seconds, 16 kHz int16)

    def add_user(self, pcm16: bytes):
        self.user.append(pcm16)

    def add_agent(self, start_s: float, pcm16: bytes, src_rate: int):
        x = np.frombuffer(pcm16, np.int16).astype(np.float32)
        n = int(len(x) * SR / src_rate)
        if n == 0:
            return
        y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)
        self.agent_chunks.append((start_s, y))

    def save(self, path: Path) -> Path:
        u = np.concatenate([np.zeros(int(self.user_offset * SR), np.int16),
                            np.frombuffer(b"".join(self.user), np.int16)])
        end = max([len(u)] + [int(s * SR) + len(a) for s, a in self.agent_chunks])
        left = np.zeros(end, np.int16)
        left[: len(u)] = u
        right = np.zeros(end, np.int16)
        for s, a in self.agent_chunks:
            i = int(s * SR)
            right[i:i + len(a)] = a[: max(0, end - i)]
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(np.stack([left, right], axis=1).tobytes())
        return path
