"""On-device TTS service (Kokoro-82M, Hindi voices) in its OWN process.

Why a separate process: PyTorch (Kokoro) and Apple MLX (Whisper) crash when they share one process on macOS
(duplicate OpenMP runtimes / Metal threads). Isolating each ML runtime in its own service is the robust fix.

    python -m app.local_tts_server --port 8082
POST /tts {"text": "...", "voice": "hf_alpha"} -> raw PCM16 mono 24 kHz
"""
from __future__ import annotations

import argparse
import sys
import threading
import types

import numpy as np
import uvicorn
from fastapi import FastAPI, Request, Response

app = FastAPI()
LOCK = threading.Lock()
PIPE = {}


def pipeline():
    if "p" not in PIPE:
        sys.modules.setdefault("spacy", types.ModuleType("spacy"))   # English G2P only; unused for Hindi
        from kokoro import KPipeline
        import os
        import torch
        # CPU, not MPS: on UNSEEN phrases (every real reply) MPS recompiles per input shape -> median 1.9 s vs
        # 0.58 s on CPU (8 threads). A repeated-sentence benchmark had wrongly suggested MPS was 2x faster.
        device = os.getenv("KOKORO_DEVICE", "cpu")
        torch.set_num_threads(int(os.getenv("KOKORO_THREADS", "8")))
        PIPE["p"] = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M", device=device)
    return PIPE["p"]


def synth(text: str, voice: str) -> bytes:
    with LOCK:
        chunks = [a.numpy() for _, _, a in pipeline()(text, voice=voice)]
    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/tts")
async def tts(req: Request):
    body = await req.json()
    import asyncio
    pcm = await asyncio.to_thread(synth, body["text"], body.get("voice", "hf_alpha"))
    return Response(pcm, media_type="application/octet-stream")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--host", default="127.0.0.1")          # 0.0.0.0 inside a container (deploy/compose.yml)
    a = ap.parse_args()
    pipeline()
    synth("नमस्ते", "hf_alpha")          # warm up
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
