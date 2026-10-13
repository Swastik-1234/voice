"""Minimal OpenAI-compatible chat server for on-device models (Apple MLX).

    python -m app.local_llm_server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8081
    python -m app.local_llm_server --model models/asha-sft-mlx --port 8081        # our fine-tuned student

Implements just what the agent uses: POST /v1/chat/completions (stream and non-stream, temperature,
max_tokens, response_format json_object best-effort) and GET /v1/models. One request at a time (a laptop
GPU serves one call); requests queue on a lock.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler

app = FastAPI()
STATE: dict = {}
LOCK = threading.Lock()
# Voice turns (stream=True) must never wait behind background JSON jobs (state tracker / judge) on a single GPU.
_voice_waiting = [0]
_vw_lock = threading.Lock()
CACHES: dict[str, tuple] = {}          # one KV cache per conversation prefix (talker vs tracker don't evict each other)
MAX_CACHES = 4


def _acquire(priority: bool):
    if priority:
        with _vw_lock:
            _voice_waiting[0] += 1
        LOCK.acquire()
        with _vw_lock:
            _voice_waiting[0] -= 1
        return
    while True:                                  # background job: yield to any waiting voice turn
        LOCK.acquire()
        with _vw_lock:
            busy = _voice_waiting[0] > 0
        if not busy:
            return
        LOCK.release()
        time.sleep(0.02)


def _prompt(body: dict) -> str:
    msgs = body["messages"]
    if (body.get("response_format") or {}).get("type") == "json_object":
        msgs = msgs + [{"role": "user", "content": "Respond with a single valid JSON object only."}]
    return STATE["tok"].apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def _generate(body: dict):
    """Yields text pieces; runs in a worker thread.

    KV prefix cache: a phone call re-sends the same system prompt + earlier turns every time, so we keep the
    attention cache from the previous request, trim it back to the longest common token prefix, and only
    prefill the new suffix. Turns ~1000-token prefills (seconds on a laptop) into tens of new tokens."""
    sampler = make_sampler(temp=float(body.get("temperature", 0.6)), top_p=0.9)
    tok = STATE["tok"]
    ids = tok.encode(_prompt(body), add_special_tokens=False)
    key = str(hash(json.dumps(body["messages"][:1], sort_keys=True)))     # system prompt identifies the job
    _acquire(priority=bool(body.get("stream")))
    try:
        cache, cached = CACHES.get(key, (None, []))
        common = 0
        for a, b in zip(cached, ids):
            if a != b:
                break
            common += 1
        common = min(common, len(ids) - 1)            # always feed at least one token
        if cache is None or not can_trim_prompt_cache(cache) or common == 0:
            cache, common = make_prompt_cache(STATE["model"]), 0
        else:
            trim_prompt_cache(cache, len(cached) - common)
        STATE["prefill_saved"] = common
        print(f"prefix cache: reused {common}/{len(ids)} prompt tokens", flush=True)
        out_ids = []
        voice = bool(body.get("stream"))
        for r in stream_generate(STATE["model"], tok, ids[common:], max_tokens=int(body.get("max_tokens") or 256),
                                 sampler=sampler, prompt_cache=cache):
            out_ids.append(r.token)
            yield r.text
            if not voice:
                # cooperative preemption: a background job hands the GPU to a waiting voice turn between tokens
                # (safe: each job owns its KV cache; the generator simply pauses)
                with _vw_lock:
                    waiting = _voice_waiting[0] > 0
                if waiting:
                    LOCK.release()
                    time.sleep(0.005)
                    _acquire(priority=False)
        # the cache holds KV for every token it has PROCESSED; the last sampled token never went back in
        CACHES.pop(key, None)
        CACHES[key] = (cache, (ids + out_ids)[: cache[0].offset])
        while len(CACHES) > MAX_CACHES:
            CACHES.pop(next(iter(CACHES)))
    finally:
        LOCK.release()


def _chunk(cid: str, model: str, text: str | None, finish: str | None = None) -> str:
    delta = {"content": text} if text is not None else {}
    return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                                  "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": STATE["name"], "object": "model"}]}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    cid, model = "chatcmpl-" + uuid.uuid4().hex[:12], body.get("model", STATE["name"])
    if body.get("stream"):
        q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def worker():
            try:
                for piece in _generate(body):
                    loop.call_soon_threadsafe(q.put_nowait, piece)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=worker, daemon=True).start()

        async def events():
            while (piece := await q.get()) is not None:
                yield _chunk(cid, model, piece)
            yield _chunk(cid, model, None, "stop")
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    text = await asyncio.to_thread(lambda: "".join(_generate(body)))
    return JSONResponse({"id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
                         "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                         "usage": {}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--adapter", default=None, help="optional MLX LoRA adapter dir")
    ap.add_argument("--port", type=int, default=8081)
    a = ap.parse_args()
    STATE["model"], STATE["tok"] = load(a.model, adapter_path=a.adapter)
    STATE["name"] = a.model
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
