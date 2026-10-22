"""Minimal OpenAI-compatible chat server for on-device models (Apple MLX).

    python -m app.local_llm_server --port 8081                                   # base student
    python -m app.local_llm_server --port 8081 --adapter models/asha-sft-mlx-adapter   # our fine-tune

Design (one laptop GPU, several kinds of request):
  * ONE scheduler thread owns MLX: it loads the model and steps every active generation. MLX compute streams
    are per-thread, so nothing MLX-related ever runs anywhere else.
  * Token-level priority: on each step the scheduler advances voice turns (stream=True) before background
    jobs (state tracker / judge). A long background JSON job can never delay a caller's reply by more than
    one token.
  * KV prefix cache per conversation prefix: a call re-sends the same system prompt + earlier turns, so only
    the new suffix is prefilled (first token ~2.5 s -> ~0.7 s on an M4).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import queue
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
JOBS: "queue.Queue[Job]" = queue.Queue()
CACHES: dict[str, tuple] = {}          # prefix key -> (cache, token ids it holds)
MAX_CACHES = 4


class Job:
    def __init__(self, body: dict, emit, done):
        self.body, self.emit, self.done = body, emit, done
        self.voice = bool(body.get("stream"))
        self.gen = None
        self.cancelled = False         # set when the HTTP client has gone away (timeout / disconnect)


def _prompt(body: dict) -> str:
    msgs = body["messages"]
    if (body.get("response_format") or {}).get("type") == "json_object":
        msgs = msgs + [{"role": "user", "content": "Respond with a single valid JSON object only."}]
    return STATE["tok"].apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def _generate(body: dict, busy_keys: set):
    """Generator of text pieces (runs only on the scheduler thread)."""
    tok = STATE["tok"]
    ids = tok.encode(_prompt(body), add_special_tokens=False)
    key = str(hash(json.dumps(body["messages"][:1], sort_keys=True)))     # system prompt identifies the job
    cache, cached = (None, []) if key in busy_keys else CACHES.pop(key, (None, []))
    busy_keys.add(key)
    try:
        common = 0
        for a, b in zip(cached, ids):
            if a != b:
                break
            common += 1
        common = min(common, len(ids) - 1)                  # always feed at least one token
        if cache is None or not can_trim_prompt_cache(cache) or common == 0:
            cache, common = make_prompt_cache(STATE["model"]), 0
        else:
            trim_prompt_cache(cache, len(cached) - common)
        print(f"prefix cache: reused {common}/{len(ids)} prompt tokens ({'voice' if body.get('stream') else 'bg'})",
              flush=True)
        out_ids = []
        sampler = make_sampler(temp=float(body.get("temperature", 0.6)), top_p=0.9)
        try:
            for r in stream_generate(STATE["model"], tok, ids[common:], max_tokens=int(body.get("max_tokens") or 256),
                                     sampler=sampler, prompt_cache=cache):
                out_ids.append(r.token)
                yield r.text
        finally:
            # Save the KV cache even when the client cancelled mid-reply (the talker races a cloud model and cancels
            # the loser): before, a cancelled turn threw the whole prefix away and EVERY turn re-read 1,300-2,000
            # prompt tokens ("reused 0/..."), so this model never got fast enough to win a single race.
            # The cache holds KV for every PROCESSED token; the last sampled token never went back in.
            if cache and cache[0].offset > 0:
                CACHES[key] = (cache, (ids + out_ids)[: cache[0].offset])
                while len(CACHES) > MAX_CACHES:
                    CACHES.pop(next(iter(CACHES)))
    finally:
        busy_keys.discard(key)


def scheduler(model_path: str, adapter: str | None, ready: threading.Event):
    STATE["model"], STATE["tok"] = load(model_path, adapter_path=adapter)
    ready.set()
    active: list[Job] = []
    busy: set = set()
    while True:
        try:                                                 # block only when idle
            while True:
                active.append(JOBS.get(block=not active))
        except queue.Empty:
            pass
        for j in [j for j in active if j.cancelled]:            # abandoned by the client: stop generating now
            active.remove(j)
            if j.gen is not None:
                j.gen.close()
        if not active:
            continue
        job = next((j for j in active if j.voice), active[0])   # voice turns first, then background
        try:
            if job.gen is None:
                job.gen = _generate(job.body, busy)
            job.emit(next(job.gen))
        except StopIteration:
            active.remove(job)
            job.done(None)
        except Exception as e:                               # never let one request kill the scheduler
            active.remove(job)
            job.done(e)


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
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    job = Job(body, emit=lambda piece: loop.call_soon_threadsafe(q.put_nowait, ("piece", piece)),
              done=lambda err: loop.call_soon_threadsafe(q.put_nowait, ("done", err)))
    JOBS.put(job)
    if body.get("stream"):
        async def events():
            try:
                while True:
                    kind, val = await q.get()
                    if kind == "piece":
                        yield _chunk(cid, model, val)
                        continue
                    yield _chunk(cid, model, None, "stop")
                    yield "data: [DONE]\n\n"
                    return
            finally:
                job.cancelled = True        # client disconnected or finished: never keep generating for nobody
        return StreamingResponse(events(), media_type="text/event-stream")
    parts = []
    try:
        while True:
            kind, val = await q.get()
            if kind == "piece":
                parts.append(val)
                continue
            if val is not None:
                return JSONResponse({"error": {"message": str(val)}}, status_code=500)
            break
    finally:
        job.cancelled = True
    return JSONResponse({"id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
                         "choices": [{"index": 0, "finish_reason": "stop",
                                      "message": {"role": "assistant", "content": "".join(parts)}}], "usage": {}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--adapter", default=None, help="optional MLX LoRA adapter dir")
    ap.add_argument("--port", type=int, default=8081)
    a = ap.parse_args()
    STATE["name"] = a.model if not a.adapter else f"{a.model}+{a.adapter}"
    ready = threading.Event()
    threading.Thread(target=scheduler, args=(a.model, a.adapter, ready), daemon=True, name="mlx-scheduler").start()
    ready.wait()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
