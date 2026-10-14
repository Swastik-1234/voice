"""FastAPI server: serves the web client and one WebSocket per call.

WebSocket protocol
  client -> server : JSON {"type":"start","mode":..,"scenario":..} | binary PCM16 16 kHz mic | JSON {"type":"end"}
  server -> client : binary PCM16 24 kHz agent audio | JSON events (ready, state, user_partial, user_final,
                     agent_text, slots, metrics, event, clear, agent_hangup, call_saved, scorecard)
"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent.playbooks import catalogue_of_modes, make_playbook
from app.analysis import audit, scorecard
from app.config import ROOT, settings
from app.pipeline.session import CallSession
from app.providers import make_judge_llm, make_llm, make_state_llm, make_stt_factory, make_tts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("server")

app = FastAPI(title="IndiaMART Voice Sales Agent")
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.on_event("startup")
async def preload_local_models():
    """On-device models take tens of seconds to load; do it once at boot, not inside a caller's first turn."""
    if settings.stt_provider == "whisper_local":
        import numpy as np
        import mlx_whisper
        from app.providers.stt_whisper_local import MLX_THREAD
        await asyncio.get_running_loop().run_in_executor(
            MLX_THREAD, lambda: mlx_whisper.transcribe(np.zeros(16000, np.float32),
                                                       path_or_hf_repo=settings.whisper_local_model, language="hi"))
        log.info("local whisper loaded")
    # Kokoro (local TTS + Cartesia fallback) runs as its own service: python -m app.local_tts_server
    await probe_providers()


async def probe_providers():
    """Ping every cloud provider once at boot. Out-of-credit / bad-key providers are tripped in the circuit
    breaker immediately, so no live call pays a failed round-trip to discover it."""
    from app.providers.llm_openai import ChainLLM, chain
    talker = chain(settings.talker, max_retries=0)

    async def ping(m):
        if m.provider in ("mlx", "ollama", "vllm"):
            return
        try:
            await m.complete([{"role": "user", "content": "hi"}], max_tokens=1, timeout=8)
            log.info("provider ok: %s", m.name)
        except Exception as e:
            ChainLLM._trip(m, str(e))
            log.warning("provider unavailable at boot: %s (%s)", m.name, str(e)[:90])
    await asyncio.gather(*[ping(m) for m in talker.members])
    if settings.tts_provider == "cartesia":
        from app.providers.tts_cartesia import CartesiaTTS
        c = CartesiaTTS()
        try:
            await c.connect()
            await c.close()
            log.info("provider ok: cartesia")
        except Exception as e:
            log.warning("cartesia unavailable at boot (%s); voice = on-device Kokoro, Devanagari script", str(e)[:80])


@app.get("/")
async def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/modes")
async def modes():
    return {"modes": catalogue_of_modes(),
            "providers": {"stt": settings.stt_provider, "llm": settings.talker.split(",")[0],
                          "tts": settings.tts_provider}}


REAL_DIR = ROOT / "data" / "asr" / "real"


@app.get("/record")
async def record_page():
    return FileResponse(ROOT / "web" / "record.html")


@app.get("/api/asr-test/sentences")
async def asr_sentences():
    data = json.loads((REAL_DIR / "sentences.json").read_text())
    for d in data:
        d["recorded"] = (REAL_DIR / f"{d['id']}.wav").exists()
    return data


@app.post("/api/asr-test/{sid}")
async def asr_upload(sid: str, req: Request):
    """Browser posts 16 kHz mono PCM16; we store it as WAV for the ASR evaluation."""
    import wave
    if not sid.isalnum():
        raise HTTPException(400)
    pcm = await req.body()
    with wave.open(str(REAL_DIR / f"{sid}.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    return {"ok": True, "seconds": round(len(pcm) / 32000, 2)}


@app.get("/api/calls")
async def calls():
    out = []
    for p in sorted(settings.calls_dir.glob("*.json"), reverse=True):
        if p.name.endswith(".score.json"):
            continue
        r = json.loads(p.read_text())
        out.append({"call_id": r["call_id"], "title": r["title"], "duration_s": r["duration_s"]})
    return out


@app.get("/api/calls/{call_id}")
async def call(call_id: str):
    p = settings.calls_dir / f"{call_id}.json"
    if not p.exists():
        raise HTTPException(404)
    s = settings.calls_dir / f"{call_id}.score.json"
    return {"call": json.loads(p.read_text()), "scorecard": json.loads(s.read_text()) if s.exists() else None}


@app.websocket("/ws")
async def ws_call(ws: WebSocket):
    await ws.accept()
    start = json.loads(await ws.receive_text())
    pb = make_playbook(start.get("mode", "buyer_qualification"), start.get("scenario"))
    send_lock = asyncio.Lock()

    async def send_json(d: dict):
        async with send_lock:
            try:
                await ws.send_text(json.dumps(d, ensure_ascii=False))
            except Exception:
                pass

    async def send_audio(b: bytes):
        async with send_lock:
            try:
                await ws.send_bytes(b)
            except Exception:
                pass

    tts = make_tts()
    session = CallSession(pb, make_stt_factory(), tts, make_llm(), send_json, send_audio, state_llm=make_state_llm())
    await session.start()
    log.info("call %s started: %s", session.id, pb.title)
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes"):
                await session.on_audio(msg["bytes"])
            elif msg.get("text"):
                if json.loads(msg["text"]).get("type") == "end":
                    break
    except WebSocketDisconnect:
        pass
    finally:
        await session.stop()
        await tts.close()
        rec = session.save()
        await send_json({"type": "call_saved", "call_id": session.id})
        log.info("call %s saved (%.1fs)", session.id, rec["duration_s"])
        if len(rec["transcript"]) >= 2:
            card = await scorecard.build(make_judge_llm(), rec)
            score_path = settings.calls_dir / f"{session.id}.score.json"
            score_path.write_text(json.dumps(card, ensure_ascii=False, indent=2))
            await send_json({"type": "scorecard", **card})
            # second-model audit of the captured lead (IndiaMART runs the same check before matchmaking)
            if any(t["role"] == "user" for t in rec["transcript"]):
                try:
                    card["audit"] = await audit.run(rec, settings.calls_dir / rec["audio"])
                    score_path.write_text(json.dumps(card, ensure_ascii=False, indent=2))
                    await send_json({"type": "audit", **card["audit"]})
                except Exception as e:
                    log.warning("audit failed: %s", e)
        try:
            await ws.close()
        except Exception:
            pass
