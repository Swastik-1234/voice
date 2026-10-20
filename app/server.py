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
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app.agent.playbooks import catalogue_of_modes, make_playbook
from app.analysis import audit, scorecard
from app.config import ROOT, settings
from app.console_api import PROVIDER_STATUS, router as console_router
from app.pipeline.session import CallSession
from app.providers import make_judge_llm, make_llm, make_state_llm, make_stt_factory, make_tts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("server")

app = FastAPI(title="IndiaMART Voice Sales Agent")
app.include_router(console_router)


@app.middleware("http")
async def no_stale_frontend(request, call_next):
    """The console is a single page: make browsers revalidate HTML/JS/CSS so a redeploy is seen immediately."""
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp
PRIVATE = ("/api/calls", "/api/leads.csv", "/record", "/api/asr-test")     # recordings, transcripts, voice uploads


def _unlocked(cookies) -> bool:
    import hmac
    return not settings.access_code or hmac.compare_digest(cookies.get("access", ""), settings.access_code)


@app.middleware("http")
async def guard(request, call_next):
    """Public deployment: an access code keeps strangers from spending the API credit, and CALL_LIBRARY=off
    keeps every recording and transcript off the web (the caller still gets their own scorecard over the call)."""
    path = request.url.path
    if not settings.call_library and path.startswith(PRIVATE):
        return Response(status_code=404)
    if path.startswith(("/api", "/record")) and not _unlocked(request.cookies):
        return Response(status_code=401)
    return await call_next(request)


@app.post("/unlock")
async def unlock(req: Request):
    code = (await req.json()).get("code", "")
    resp = Response(status_code=204)
    import hmac
    if not settings.access_code or not hmac.compare_digest(code, settings.access_code):
        return Response(status_code=401)
    resp.set_cookie("access", code, httponly=True, samesite="strict", secure=req.url.scheme == "https",
                    max_age=30 * 86400)
    return resp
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
            PROVIDER_STATUS[m.name] = "on-device"
            return
        try:
            await m.complete([{"role": "user", "content": "hi"}], max_tokens=1, timeout=8)
            PROVIDER_STATUS[m.name] = "ok"
            log.info("provider ok: %s", m.name)
        except Exception as e:
            ChainLLM._trip(m, str(e))
            PROVIDER_STATUS[m.name] = "out of credit" if "402" in str(e) else "unavailable"
            log.warning("provider unavailable at boot: %s (%s)", m.name, str(e)[:90])
    await asyncio.gather(*[ping(m) for m in talker.members])
    if settings.tts_provider == "cartesia":
        from app.providers.tts_cartesia import CartesiaTTS
        c = CartesiaTTS()
        try:
            await c.connect()
            await c.close()
            PROVIDER_STATUS["cartesia (tts)"] = "ok"
            log.info("provider ok: cartesia")
        except Exception as e:
            PROVIDER_STATUS["cartesia (tts)"] = "out of credit → Kokoro on-device" if "402" in str(e) else "unavailable"
            log.warning("cartesia unavailable at boot (%s); voice = on-device Kokoro, Devanagari script", str(e)[:80])


@app.get("/")
async def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/modes")
async def modes():
    from app.agent.knowledge import BASIC_MONTHLY_PLAN
    return {"modes": catalogue_of_modes(), "plan": BASIC_MONTHLY_PLAN, "call_library": settings.call_library,
            "providers": {"stt": settings.stt_provider, "llm": next((x for x in settings.talker.split(",")
                          if PROVIDER_STATUS.get(x) in (None, "ok", "on-device")), settings.talker.split(",")[0]),
                          "tts_effective": {"sarvam": "sarvam bulbul", "cartesia": "cartesia", "local": "kokoro (on-device)"}
                          .get(settings.tts_provider, settings.tts_provider),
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


@app.get("/api/calls/{call_id}")
async def call(call_id: str):
    p = settings.calls_dir / f"{call_id}.json"
    if not p.exists():
        raise HTTPException(404)
    s = settings.calls_dir / f"{call_id}.score.json"
    return {"call": json.loads(p.read_text()), "scorecard": json.loads(s.read_text()) if s.exists() else None}


async def post_call(rec: dict, send_json):
    """Scorecard (LLM judge + speech analytics + follow-up draft), then the second-model audit."""
    score_path = settings.calls_dir / f"{rec['call_id']}.score.json"
    card = await scorecard.build(make_judge_llm(), rec)
    score_path.write_text(json.dumps(card, ensure_ascii=False, indent=2))
    await send_json({"type": "scorecard", **card})
    if any(t["role"] == "user" for t in rec["transcript"]):
        try:
            card["audit"] = await audit.run(rec, settings.calls_dir / rec["audio"])
            score_path.write_text(json.dumps(card, ensure_ascii=False, indent=2))
            await send_json({"type": "audit", **card["audit"]})
        except Exception as e:
            log.warning("audit failed: %s", e)


@app.websocket("/ws")
async def ws_call(ws: WebSocket):
    if not _unlocked(ws.cookies):
        await ws.close(code=4401)
        return
    await ws.accept()
    start = json.loads(await ws.receive_text())
    mode, scenario = start.get("mode", "buyer_qualification"), start.get("scenario")
    if mode == "trainer" and start.get("vary"):
        # same person and psychology, new business/numbers/hidden worry, so trainees can't memorise the call
        import random
        from app.agent.persona_gen import random_persona
        from app.agent.playbooks import TRAINER_PERSONAS
        base = next((p for p in TRAINER_PERSONAS if p["id"] == scenario), TRAINER_PERSONAS[0])
        scenario = random_persona(random.Random(), base.get("archetype"), base=base)
    pb = make_playbook(mode, scenario)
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
    session.source = "simulator" if start.get("source") == "simulator" else "live"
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
            # post-call work must finish even if the caller's socket is already gone (shield from cancellation)
            await asyncio.shield(asyncio.ensure_future(post_call(rec, send_json)))
        try:
            await ws.close()
        except Exception:
            pass


@app.websocket("/exotel/ws")
async def exotel_call(ws: WebSocket):
    """A phone call through Exotel's Voicebot applet, running the same CallSession as the browser."""
    import base64
    import hmac
    from app.telephony.exotel import ExotelBridge
    got = ws.headers.get("authorization", "")
    want = "Basic " + base64.b64encode(settings.exotel_auth.encode()).decode() if settings.exotel_auth else ""
    if not want or not hmac.compare_digest(got, want):
        await ws.close(code=4401)
        return
    await ws.accept()
    start, bridge, session, tts = None, None, None, None
    try:
        while start is None:                                   # "connected", then "start"
            m = json.loads(await ws.receive_text())
            if m.get("event") == "start":
                start = m
        params = {**dict(ws.query_params), **(start["start"].get("custom_parameters") or {})}
        rate = int((start["start"].get("media_format") or {}).get("sample_rate") or 8000)
        pb = make_playbook(params.get("mode", "trainer"), params.get("scenario") or "sunil_angry")
        bridge = ExotelBridge(ws, rate, start["stream_sid"], settings.tts_sample_rate)
        tts = make_tts()
        session = CallSession(pb, make_stt_factory(), tts, make_llm(), bridge.send_json, bridge.send_audio,
                              state_llm=make_state_llm())
        session.source = "phone"
        await session.start()
        log.info("phone call %s started (%d Hz, call %s): %s", session.id, rate, start["start"].get("call_sid"), pb.title)
        while True:
            m = json.loads(await ws.receive_text())
            ev = m.get("event")
            if ev == "media":
                await session.on_audio(bridge.decode_media(m))
            elif ev == "stop":
                break
            if (bridge.hangup or session.ended) and bridge.drained():   # the goodbye has finished playing
                break
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if bridge:
            await bridge.close()
        if session:
            await session.stop()
            await tts.close()
            rec = session.save()
            log.info("phone call %s saved (%.1fs)", session.id, rec["duration_s"])
            if len(rec["transcript"]) >= 2:
                async def _quiet(d):
                    pass
                await asyncio.shield(asyncio.ensure_future(post_call(rec, _quiet)))
        try:
            await ws.close()
        except Exception:
            pass
