"""Gateway: serves the console and its APIs, resolves the agent for each call and routes it to a call worker
(app/platform). ROLE=all (default) also runs one call worker and the bus consumers in this process.

WebSocket protocol
  client -> server : JSON {"type":"start","mode":..,"scenario":..} | binary PCM16 16 kHz mic | JSON {"type":"end"}
  server -> client : binary PCM16 24 kHz agent audio | JSON events (ready, state, user_partial, user_final,
                     agent_text, slots, metrics, event, clear, agent_hangup, call_saved, scorecard)
"""
from __future__ import annotations

import asyncio
import os
import json
import time
import logging

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import ROOT, settings
from app.console_api import PROVIDER_STATUS
from app.console_api import router as console_router
from app.platform import agents, backfill, db
from app.platform.consumers import reaper_loop, run_consumers
from app.platform.router import resolve_start, route_browser_call
from app.platform.worker import (
    CallWorker,
    compat_account,
    compat_token_ok,
    exotel_authorized,
    phone_provider,
    twilio_enabled,
    vonage_enabled,
)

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


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    """Any unhandled error: a readable message with a reference the operator can find in the log, never a bare 500."""
    import secrets as _s
    ref = _s.token_hex(4)
    log.exception("unhandled error %s on %s %s", ref, request.method, request.url.path)
    return JSONResponse({"detail": f"Something went wrong on the server (reference {ref}). Try again; if it keeps "
                                   f"happening, share the reference."}, status_code=500)


@app.middleware("http")
async def guard(request, call_next):
    """Every /api and /record request is made by a known principal (signed-in user, API key, or - until the first
    account exists - the access code) with a high enough role; it is scoped to that principal's business.
    CALL_LIBRARY=off still keeps every recording and transcript off the web."""
    from app.platform import auth
    path = request.url.path
    if not settings.call_library and path.startswith(PRIVATE):
        return Response(status_code=404)
    if path.startswith(("/api", "/record")):
        p = await auth.principal(request.cookies, dict(request.headers))
        if p is None:
            return Response(status_code=401)
        if not p.can(auth.required_role(request.method, path)):
            return JSONResponse({"detail": f"your role ({p.role}) cannot do this"}, status_code=403)
        request.state.principal = p
    return await call_next(request)


@app.post("/unlock")
async def unlock(req: Request):
    from app.platform import auth
    code = (await req.json()).get("code", "")
    import hmac
    if await auth.users_exist() or not settings.access_code or not hmac.compare_digest(code, settings.access_code):
        return Response(status_code=401)
    resp = Response(status_code=204)
    resp.set_cookie("access", code, httponly=True, samesite="strict", secure=req.url.scheme == "https",
                    max_age=30 * 86400)
    return resp


# ------------------------------------------------------------------ sign-in
@app.get("/auth/me")
async def auth_me(request: Request):
    from app.platform import auth
    p = await auth.principal(request.cookies, dict(request.headers))
    mode = "accounts" if await auth.users_exist() else ("code" if settings.access_code else "open")
    if p is None:
        return JSONResponse({"signed_in": False, "mode": mode}, status_code=401)
    return {"signed_in": True, "mode": mode, "kind": p.kind, "role": p.role, "name": p.name or p.actor,
            "business_id": p.business_id, "actor": p.actor}


@app.post("/auth/login")
async def auth_login(request: Request):
    from app.platform import auth
    try:
        b = await request.json()
    except Exception:
        b = {}
    ip = request.client.host if request.client else ""
    got = await auth.login(str(b.get("email", "")), str(b.get("password", "")))
    if got is None:
        await auth.audit(None, "auth.login_failed", str(b.get("email", ""))[:200], ip=ip)
        return JSONResponse({"detail": "Email or password is wrong."}, status_code=401)
    u, m = got
    await auth.audit(auth.Principal("user", m.business_id, m.role, f"user:{u.email}", u.id), "auth.login", u.email, ip=ip)
    resp = JSONResponse({"ok": True, "name": u.name, "role": m.role})
    resp.set_cookie(auth.COOKIE, auth.make_session(u.id, m.business_id), httponly=True, samesite="lax",
                    secure=request.url.scheme == "https", max_age=auth.SESSION_S)
    return resp


@app.post("/auth/logout")
async def auth_logout():
    from app.platform import auth
    resp = Response(status_code=204)
    resp.delete_cookie(auth.COOKIE)
    return resp


@app.post("/auth/setup")
async def auth_setup(request: Request):
    """The invited person opens their one-time link and chooses their own password."""
    from app.platform import auth
    b = await request.json()
    try:
        u = await auth.accept_invite(str(b.get("token", "")), str(b.get("password", "")))
    except ValueError as e:
        return JSONResponse({"detail": str(e)}, status_code=400)
    if u is None:
        return JSONResponse({"detail": "This link has expired or was already used. Ask for a new invite."}, status_code=400)
    await auth.audit(None, "auth.invite_accepted", u.email)
    return {"ok": True, "email": u.email}


WEB = ROOT / os.getenv("WEB_DIR", "web")        # WEB_DIR=web-v2 serves the redesigned console (the hosted deploy does)
app.mount("/static", StaticFiles(directory=WEB), name="static")


# ROLE=all: this process is gateway + one call worker + the bus consumers. ROLE=gateway: routing only.
LOCAL_WORKER: CallWorker | None = CallWorker(url="local", capacity=settings.worker_capacity) if settings.role == "all" else None


@app.on_event("startup")
async def boot_platform():
    from app.platform import telemetry
    telemetry.init()                       # no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set
    await db.init_db()
    await agents.seed()
    n = await backfill.import_calls()
    if n:
        log.info("imported %d saved calls into the database", n)
    if settings.role == "all":
        await run_consumers(name="local")
        asyncio.create_task(reaper_loop())
        if settings.tts_provider in ("sarvam", "cartesia", "local"):
            from app.platform.health import monitor_loop
            asyncio.create_task(monitor_loop())          # backup voice up, credit outages alerted and retried
        LOCAL_WORKER.start_heartbeat()
    log.info("platform up: role=%s db=%s bus=%s", settings.role, settings.database_url.split("://")[0],
             "redis" if settings.redis_url else "in-process")


@app.on_event("startup")
async def preload_local_models():
    """On-device models take tens of seconds to load; do it once at boot, not inside a caller's first turn."""
    if settings.stt_provider == "whisper_local":
        import mlx_whisper
        import numpy as np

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
    if settings.fake_providers:
        return                                       # drill mode: no provider is called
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
    return FileResponse(WEB / "index.html")


@app.get("/api/modes")
async def modes(request: Request):
    from app.agent.knowledge import BASIC_MONTHLY_PLAN
    p = getattr(request.state, "principal", None)
    return {"livekit": livekit_enabled(), "modes": await agents.catalogue(p.business_id if p else None), "plan": BASIC_MONTHLY_PLAN, "call_library": settings.call_library,
            "providers": {"stt": settings.stt_provider, "llm": next((x for x in settings.talker.split(",")
                          if PROVIDER_STATUS.get(x) in (None, "ok", "on-device")), settings.talker.split(",")[0]),
                          "tts_effective": {"sarvam": "sarvam bulbul", "cartesia": "cartesia", "local": "kokoro (on-device)"}
                          .get(settings.tts_provider, settings.tts_provider),
                          "tts": settings.tts_provider},
            "phone": phone_provider()}


REAL_DIR = ROOT / "data" / "asr" / "real"


@app.get("/record")
async def record_page():
    return FileResponse(WEB / "record.html")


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


def livekit_enabled() -> bool:
    return bool(settings.livekit_url and settings.livekit_api_key and settings.livekit_api_secret)


@app.post("/api/livekit/session")
async def livekit_session(request: Request):
    """A WebRTC call: a fresh LiveKit room, the agent joins it (in this process's call worker), the browser gets a
    15-minute token for that room only. Same agents, same call engine as the WebSocket path."""
    import secrets as _s

    from app.telephony.livekit_rtc import access_token, run_agent
    if not livekit_enabled():
        raise HTTPException(400, "LiveKit is not configured (LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET).")
    if LOCAL_WORKER is None:
        raise HTTPException(501, "WebRTC calls run in the gateway's own call worker (ROLE=all) for now.")
    p = request.state.principal
    body = await request.json()
    msg = await resolve_start(body)
    if msg is None or msg.get("business_id") != p.business_id:
        raise HTTPException(404, "That agent does not exist.")
    if not LOCAL_WORKER.try_reserve():
        raise HTTPException(503, "All lines are busy. Try again in a minute.")
    room = f"call-{_s.token_hex(6)}"
    caller = f"caller-{_s.token_hex(4)}"
    agent_token = access_token(settings.livekit_api_key, settings.livekit_api_secret, room, "asha", "Asha", agent=True)
    prewarm = bool(body.get("prewarm"))                # connect now, start when the user presses Start
    asyncio.create_task(run_agent(LOCAL_WORKER, settings.livekit_url, agent_token, msg, caller,
                                  max_wait_s=60.0 if prewarm else 30.0, prewarm=prewarm))
    from app.platform import auth
    await auth.audit(p, "call.webrtc", room, {"agent_id": msg.get("agent_id")})
    return {"url": settings.livekit_public_url or settings.livekit_url, "room": room, "identity": caller, "prewarm": prewarm,
            "token": access_token(settings.livekit_api_key, settings.livekit_api_secret, room, caller, p.name or "caller")}


@app.websocket("/ws")
async def ws_call(ws: WebSocket):
    """Browser calls. The gateway resolves the agent, the session router picks a call worker (in-process for
    ROLE=all, a remote one when split), and the media flows to it."""
    from app.platform import auth
    p = await auth.principal(dict(ws.cookies), dict(ws.headers))
    if p is None or not p.can("operator"):
        await ws.close(code=4401 if p is None else 4403)
        return
    await ws.accept()
    start = json.loads(await ws.receive_text())
    await route_browser_call(ws, start, local_worker=LOCAL_WORKER, business_id=p.business_id)


EXOTEL_PENDING: dict[str, tuple[float, dict]] = {}
EXOTEL_REACHED: dict[str, float] = {}                  # call sid -> when Exotel fetched /exotel/voicebot     # call sid -> (placed at, agent chosen in the console)


@app.get("/exotel/voicebot")
async def exotel_voicebot(request: Request):
    """Exotel's Voicebot applet with an https URL: Exotel asks here for each call's stream address. The call is
    confirmed with Exotel's API (it must be a real call on our account), then a one-call token is issued."""
    from urllib.parse import urlencode

    import httpx

    from app.platform.worker import exotel_secret
    from app.telephony.twilio import make_token
    p = dict(request.query_params)
    call_sid = p.get("CallSid") or p.get("call_sid") or ""
    if not settings.exotel_auth or not call_sid:
        raise HTTPException(404)
    if not (settings.exotel_api_key and settings.exotel_api_token and settings.exotel_sid):
        log.warning("exotel voicebot: refused, EXOTEL_SID / EXOTEL_API_KEY / EXOTEL_API_TOKEN not set")
        raise HTTPException(403)
    url = f"https://{settings.exotel_subdomain}/v1/Accounts/{settings.exotel_sid}/Calls/{call_sid}.json"
    async with httpx.AsyncClient(timeout=4) as c:
        r = await c.get(url, auth=(settings.exotel_api_key, settings.exotel_api_token))
    if r.status_code != 200:
        log.warning("exotel voicebot: call %s not confirmed by Exotel (%s)", call_sid[:10], r.status_code)
        raise HTTPException(403)
    base = _public_base(request) or ""
    q = {"call": call_sid, "token": make_token(exotel_secret(), call_sid), "sample-rate": p.get("sample-rate", "16000")}
    chosen = (EXOTEL_PENDING.pop(call_sid, (0, None))[1]) or {}
    EXOTEL_REACHED[call_sid] = time.time()                 # Exotel got through to us: the console can stop worrying
    for k in ("agent_id", "mode", "scenario", "vary"):
        if chosen.get(k) or p.get(k):
            q[k] = chosen.get(k) or p[k]
    if chosen.get("agent_id"):
        q.pop("scenario", None)                      # the console's choice wins over the flow's default
    log.info("exotel voicebot: call %s confirmed, stream issued", call_sid[:10])
    return {"url": _ws_url(base, "/exotel/ws") + "?" + urlencode(q)}


@app.websocket("/exotel/ws")
async def exotel_call(ws: WebSocket):
    """A phone call through Exotel's Voicebot applet, on this process's call worker (ROLE=all). When split, point
    the applet at a worker's /exotel/ws instead: phone media goes straight to the worker."""
    if LOCAL_WORKER is None or not settings.exotel_auth:
        await ws.close(code=4401)
        return
    await ws.accept()
    # Basic auth or a query token now; otherwise the one-call token is checked on Exotel's "start" message
    await LOCAL_WORKER.serve_exotel(ws, basic_ok=exotel_authorized(ws))


# ------------------------------------------------------------------ Twilio: real phone calls
def _public_base(request: Request) -> str | None:
    """How Twilio reaches this server: PUBLIC_URL, else the host the console was opened on (a tunnel works)."""
    if settings.public_url:
        return settings.public_url
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or ""
    if not host or host.split(":")[0] in ("localhost", "127.0.0.1", "0.0.0.0", "[::1]") or host.endswith(".local"):
        return None
    proto = request.headers.get("x-forwarded-proto") or "https"           # Twilio only connects over TLS
    return f"{proto}://{host}"


def _ws_url(base: str, path: str = "/twilio/ws") -> str:
    return ("wss://" + base[len("https://"):] if base.startswith("https://") else "ws://" + base[len("http://"):]) + path


@app.post("/api/phone/call")
@app.post("/api/twilio/call")
async def phone_call(request: Request):
    """"Call my phone": the phone provider (Vonage or Twilio, see phone_provider) rings `to`; once answered, the
    call streams to this server's /vonage/ws or /twilio/ws with this agent and a signed token."""
    import re
    from urllib.parse import urlencode

    from app.telephony.twilio import TwilioError, make_token
    provider = phone_provider()
    if provider is None:
        raise HTTPException(400, "Phone calls are off: set VONAGE_APPLICATION_ID, VONAGE_PRIVATE_KEY and VONAGE_FROM "
                                 "(or the TWILIO_* settings) in .env.")
    body = await request.json()
    to = re.sub(r"[\s\-()]", "", str(body.get("to") or ""))
    if re.fullmatch(r"[6-9]\d{9}", to):                      # a bare Indian mobile number
        to = "+91" + to
    if not re.fullmatch(r"\+[1-9]\d{7,14}", to):
        raise HTTPException(400, "Enter the number with its country code, e.g. +91 98xxxxxxxx.")
    start = await resolve_start({"agent_id": body.get("agent_id"), "mode": body.get("mode") or "trainer"})
    if start is None:
        raise HTTPException(404, "That agent does not exist.")
    base = _public_base(request)
    if not base and provider != "exotel":       # Exotel's flow already holds the public address; the others need one now
        raise HTTPException(400, "The phone network cannot reach localhost. Open the console through its public link "
                                 "(the tunnel) or set PUBLIC_URL in .env.")
    aid = start["agent_id"]
    params = {"agent_id": aid, "mode": start["kind"], "vary": "1" if body.get("vary") else "0"}
    try:
        if provider == "exotel":
            # Exotel rings the caller and runs the flow; its Voicebot asks /exotel/voicebot for the stream, which
            # confirms the call with Exotel's API and issues a one-call token. The agent is chosen in the flow's URL.
            import httpx
            local = "0" + to[3:] if to.startswith("+91") else to
            async with httpx.AsyncClient(timeout=15) as cl:
                r = await cl.post(f"https://{settings.exotel_subdomain}/v1/Accounts/{settings.exotel_sid}/Calls/connect.json",
                                  data={"From": local, "CallerId": settings.exotel_caller_id, "CallType": "trans",
                                        "Url": f"http://my.exotel.com/{settings.exotel_sid}/exoml/start_voice/{settings.exotel_flow_id}"},
                                  auth=(settings.exotel_api_key, settings.exotel_api_token))
            reply = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code >= 300:
                err = ((reply.get("RestException") or {}).get("Message") if isinstance(reply.get("RestException"), dict)
                       else str(reply.get("RestException") or r.text))[:300]
                raise TwilioError(r.status_code, f"Exotel: {err}. On a trial account Exotel only calls your verified number.")
            c = reply.get("Call") or {}
            ref = c.get("Sid")
            if ref:                                   # the flow's URL names a default agent: this call uses the chosen one
                EXOTEL_PENDING[ref] = (time.time(), {"agent_id": aid, "mode": start["kind"], "vary": params["vary"]})
                for k in [k for k, (t, _) in EXOTEL_PENDING.items() if time.time() - t > 600]:
                    EXOTEL_PENDING.pop(k, None)
            c = {"status": c.get("Status")}
        elif provider == "vonage":
            from app.telephony import vonage
            params["token"] = make_token(vonage.secret(settings.vonage_private_key), aid)
            c = await vonage.create_call(settings.vonage_application_id, settings.vonage_private_key, settings.vonage_from,
                                         to, vonage.stream_ncco(_ws_url(base, "/vonage/ws"), params),
                                         event_url=f"{base}/vonage/event")
            ref = c.get("uuid")
        else:                                                    # Twilio protocol: Twilio or SignalWire
            from app.telephony.twilio import create_call
            acct = compat_account() if provider == "signalwire" else {
                "api": "https://api.twilio.com/2010-04-01", "sid": settings.twilio_account_sid,
                "token": settings.twilio_auth_token, "from": settings.twilio_from}
            params["token"] = make_token(acct["token"], aid)
            c = await create_call(acct["sid"], acct["token"], acct["from"], to, url=f"{base}/twilio/twiml?{urlencode(params)}",
                                  api_base=acct["api"])
            ref = c.get("sid")
    except TwilioError as e:
        hint = (" On a trial account, verify this number first in the Twilio console (Phone Numbers > Verified Caller IDs)."
                if e.code in (21219, 21608) else "")
        msg = e.message if e.message.startswith(("Vonage", "Exotel")) else f"{provider.title()}: {e.message}"
        raise HTTPException(502, f"{msg}{hint}") from e
    except Exception as e:                       # network: timeout, DNS, connection reset (was a bare 500)
        import httpx
        if not isinstance(e, (httpx.HTTPError, OSError, TimeoutError)):
            raise
        log.warning("%s: could not reach the phone provider: %r", provider, e)
        raise HTTPException(502, f"Could not reach {provider.title()} ({type(e).__name__}). Check this computer's internet "
                                 f"connection and try again.") from e
    log.info("%s: calling %s****%s with %s (call %s)", provider, to[:3], to[-2:], aid, ref)
    from app.platform import auth
    await auth.audit(getattr(request.state, "principal", None), "phone.call", f"…{to[-4:]}",   # never the full number
                     {"provider": provider, "agent_id": body.get("agent_id")})
    return {"ok": True, "provider": provider, "call_sid": ref, "status": c.get("status")}


@app.get("/api/phone/call/{sid}")
async def phone_call_status(sid: str):
    """Did the phone network reach this server for that call? (The console asks ~every 2 s after "Call my phone": when
    the tunnel's address changed, Exotel rings the phone but cannot reach the agent, and the call just drops.)"""
    for k in [k for k, t in EXOTEL_REACHED.items() if time.time() - t > 3600]:
        EXOTEL_REACHED.pop(k, None)
    return {"reached": sid in EXOTEL_REACHED}


@app.api_route("/vonage/event", methods=["GET", "POST"])
async def vonage_event(request: Request):
    """Vonage call events (ringing, answered, completed, failed...): logged, so a failed call says why."""
    try:
        ev = await request.json() if request.method == "POST" else dict(request.query_params)
    except ValueError:
        ev = {}
    log.info("vonage event: %s %s %s", ev.get("status"), ev.get("reason") or ev.get("detail") or "", ev.get("uuid", "")[:8])
    return {"ok": True}


@app.get("/vonage/answer")
async def vonage_answer(request: Request):
    """Inbound (VONAGE_INBOUND=on): the application's answer URL. Returns the NCCO that connects the call to us,
    with the agent assigned to the dialled number on the Agents page (else the default)."""
    from app.telephony import vonage
    from app.telephony.twilio import make_token
    if not (vonage_enabled() and settings.vonage_inbound):
        raise HTTPException(404)
    to = "+" + request.query_params.get("to", "").lstrip("+")
    aid = await agents.agent_for_number(to) or ""
    if not aid:
        r = await resolve_start({"mode": "trainer", "scenario": "sunil_angry"})
        aid = r["agent_id"] if r else ""
    base = _public_base(request) or ""
    return vonage.stream_ncco(_ws_url(base, "/vonage/ws"),
                              {"agent_id": aid, "token": make_token(vonage.secret(settings.vonage_private_key), aid)})


@app.websocket("/vonage/ws")
async def vonage_stream(ws: WebSocket):
    """Vonage media for a phone call, on this process's call worker (ROLE=all)."""
    if LOCAL_WORKER is None or not vonage_enabled():
        await ws.close(code=4401)
        return
    await ws.accept()
    await LOCAL_WORKER.serve_vonage(ws)


@app.api_route("/twilio/twiml", methods=["GET", "POST"])
async def twilio_twiml(request: Request):
    """Twilio fetches this when an outbound "Call my phone" call is answered: the stream TwiML for that agent.
    The signed token in the URL (made by /api/twilio/call) is the authorisation; it is passed on to the stream."""
    from app.telephony.twilio import stream_twiml
    p = dict(request.query_params)
    if not twilio_enabled() or not compat_token_ok(p.get("agent_id", ""), p.get("token", "")):
        raise HTTPException(403)
    base = _public_base(request) or ""
    xml = stream_twiml(_ws_url(base), {k: p.get(k) for k in ("agent_id", "mode", "vary", "token")})
    return Response(xml, media_type="application/xml")


@app.post("/twilio/voice")
async def twilio_voice(request: Request):
    """Inbound: someone dialled the Twilio number. Point the number's "A call comes in" webhook here (HTTP POST).
    The agent is the one assigned to that number on the Agents page (else the default)."""
    from app.telephony.twilio import make_token, stream_twiml, valid_signature
    if not twilio_enabled():
        raise HTTPException(404)
    from urllib.parse import parse_qsl
    form = dict(parse_qsl((await request.body()).decode(), keep_blank_values=True))
    base = _public_base(request) or ""
    if not valid_signature(compat_account()["token"], base + request.url.path, form, request.headers.get("x-twilio-signature", "")):
        log.warning("twilio webhook refused: bad signature")
        raise HTTPException(403)
    aid = await agents.agent_for_number(form.get("To", "")) or ""
    if not aid:
        r = await resolve_start({"mode": "trainer", "scenario": "sunil_angry"})
        aid = r["agent_id"] if r else ""
    xml = stream_twiml(_ws_url(base), {"agent_id": aid, "token": make_token(compat_account()["token"], aid)})
    return Response(xml, media_type="application/xml")


@app.websocket("/twilio/ws")
async def twilio_stream(ws: WebSocket):
    """Twilio media stream for a phone call, on this process's call worker (ROLE=all)."""
    if LOCAL_WORKER is None or not twilio_enabled():
        await ws.close(code=4401)
        return
    await ws.accept()
    await LOCAL_WORKER.serve_twilio(ws)
