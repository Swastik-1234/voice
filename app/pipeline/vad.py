"""Silero VAD (v5, ONNX) - a ~2 MB neural net that outputs P(speech) for every 32 ms of audio.

Why not just volume? Fans, traffic and keyboard noise are loud; Silero is trained to tell
speech from noise, which matters for Indian phone-call environments (shop floors, roads).
"""
from __future__ import annotations

import numpy as np
import onnxruntime as ort

from app.config import ROOT

FRAME = 512          # samples per inference at 16 kHz = 32 ms
CONTEXT = 64         # v5 expects the last 64 samples of the previous frame prepended


class SileroVAD:
    _session: ort.InferenceSession | None = None

    def __init__(self, sample_rate: int = 16000):
        if SileroVAD._session is None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            SileroVAD._session = ort.InferenceSession(str(ROOT / "models" / "silero_vad.onnx"), opts)
        self.sr = np.array(sample_rate, dtype=np.int64)
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)
        self.buf = np.zeros(0, dtype=np.float32)

    def process(self, pcm16: bytes) -> list[float]:
        """Feed any amount of audio; returns one speech probability per complete 32 ms frame."""
        self.buf = np.concatenate([self.buf, np.frombuffer(pcm16, np.int16).astype(np.float32) / 32768.0])
        probs = []
        while len(self.buf) >= FRAME:
            frame, self.buf = self.buf[:FRAME], self.buf[FRAME:]
            x = np.concatenate([self.context, frame])[None, :]
            out, self.state = self._session.run(None, {"input": x, "state": self.state, "sr": self.sr})
            self.context = x[0, -CONTEXT:]
            probs.append(float(out[0][0]))
        return probs
