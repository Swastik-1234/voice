"""Call worker: a stateful orchestrator that owns live calls, up to a fixed capacity.

It is handed a call that the gateway has already resolved (agent id, version and config travel in the start
message), so it never needs the database. During the call it only publishes events to the bus; at the end it writes
the redacted record and the recording to the blob store and publishes call.ended. Results produced later (the
scorecard, the audit) come back over the bus and are forwarded to the caller's browser if it is still connected.

Roles:
  ROLE=all     the gateway runs one worker in-process (the local default)
  ROLE=worker  this process is only a worker: python -m app.platform.worker --port 8801 (registers itself in Redis
               with its URL and capacity; the gateway's session router finds it there)
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import socket
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from app.config import settings
from app.platform import live
from app.platform.blobs import audio_key, blobs, record_key
from app.platform.bus import CALLS, bus

log = logging.getLogger("worker")
RESULT_WAIT_S = float(os.getenv("RESULT_WAIT_S", "240"))       # how long a browser waits for its scorecard


# provider factories, looked up at call time (tests patch these)
def make_stt_factory():
    from app.providers import make_stt_factory as f
    return f()


def make_tts():
    from app.providers import make_tts as f
    return f()


def make_llm():
    from app.providers import make_llm as f
    return f()


def make_state_llm():
    from app.providers import make_state_llm as f
    return f()


class Tap:
    """Turns the messages a CallSession sends its client into ordered bus events (one pump task per call, so
    events leave in the order they happened, and the call never waits on the bus)."""

    def __init__(self, call_id: str, clock):
        self.call_id, self.clock = call_id, clock
        self.q: asyncio.Queue = asyncio.Queue()
        self.seq, self.last_user, self.last_agent = 0, None, None
        self.pump = asyncio.create_task(self._pump())

    def emit(self, ev: dict):
        self.q.put_nowait({**ev, "call_id": self.call_id})

    def client_msg(self, d: dict):
        t = d.get("type")
        if t == "user_final":
            self.last_user = self.seq
            self.emit({"type": "call.turn", "seq": self.seq, "role": "user", "text": d.get("text"), "t": round(self.clock(), 2),
                       "asr_confidence": d.get("confidence")})
            self.seq += 1
        elif t == "agent_text":
            if d.get("replace") and self.last_agent is not None:
                self.emit({"type": "call.turn_update", "seq": self.last_agent, "text": d.get("text"), "interrupted": True})
            elif d.get("text"):
                self.last_agent = self.seq
                self.emit({"type": "call.turn", "seq": self.seq, "role": "assistant", "text": d.get("text"), "t": round(self.clock(), 2),
                           "interrupted": bool(d.get("interrupted"))})
                self.seq += 1
        elif t == "user_retract" and self.last_user is not None:
            self.emit({"type": "call.turn_retract", "seq": self.last_user})
        elif t == "agent_retract" and self.last_agent is not None:
            self.emit({"type": "call.turn_retract", "seq": self.last_agent})
            self.last_agent = None
        elif t == "metrics":
            self.emit({"type": "call.metrics", **{k: v for k, v in d.items() if k != "type"}})
        elif t == "event":
            self.emit({"type": "call.event", **{k: v for k, v in d.items() if k != "type"}})

    async def _pump(self):
        while True:
            ev = await self.q.get()
            if ev is None:
                return
            try:
                await bus().publish(CALLS, ev)
            except Exception as e:                       # the bus is down: the call goes on, the event is lost
                log.warning("bus publish failed (%s): %s", ev.get("type"), e)

    async def close(self):
        self.q.put_nowait(None)
        try:
            await asyncio.wait_for(self.pump, 5)
        except asyncio.TimeoutError:
            self.pump.cancel()


class CallRun:
    """One live call on this worker, whatever the transport (browser WebSocket or a phone line bridge)."""

    def __init__(self, worker: "CallWorker", start: dict, send_json, send_audio, source: str = "live",
                 transport: str = "websocket"):
        # transport = how the audio travels: websocket | livekit | exotel | twilio | vonage (kept on the call record,
        # so the scoreboard and dashboards can compare lines)
        self.worker, self.start_msg, self.source, self.transport = worker, start, source, transport
        self.client_send_json, self.send_audio = send_json, send_audio
        self.session = self.tts = self.tap = None
        self.state, self.started_at = "starting", time.time()
        self._live_t = 0.0

    async def send_json(self, d: dict):
        if self.tap:
            self.tap.client_msg(d)
        if d.get("type") == "state":
            self.state = d.get("state")
            await self._publish_live(force=True)
        await self.client_send_json(d)

    async def _publish_live(self, force: bool = False):
        if not self.session or (not force and time.time() - self._live_t < 3):
            return
        self._live_t = time.time()
        try:
            await live.put_call({"call_id": self.session.id, "agent_id": self.start_msg.get("agent_id"), "mode": self.session.pb.id,
                                 "title": self.session.pb.title, "state": self.state, "worker": self.worker.id,
                                 "started_at": self.started_at, "turns": self.tap.seq if self.tap else 0, "source": self.source})
        except Exception as e:
            log.debug("live state update failed: %s", e)

    async def start(self):
        from app.agent.persona_gen import random_persona
        from app.pipeline.session import CallSession
        from app.platform.agents import playbook
        m = self.start_msg
        kind, config = m["kind"], json.loads(json.dumps(m["config"]))
        if kind == "trainer" and m.get("vary"):
            # same person and psychology, new business/numbers/hidden worry, so trainees can't memorise the call
            p = config["persona"]
            config["persona"] = random_persona(random.Random(), p.get("archetype"), base=p)
        pb = playbook(kind, config)
        self.tts = make_tts()
        self.session = CallSession(pb, make_stt_factory(), self.tts, make_llm(), self.send_json, self.send_audio,
                                   state_llm=make_state_llm())
        self.session.set_line(self.source)
        self.tap = Tap(self.session.id, self.session.now)
        self.tap.emit({"type": "call.started", "business_id": m.get("business_id"), "agent_id": m.get("agent_id"),
                       "agent_version": m.get("agent_version"), "mode": pb.id, "title": pb.title, "source": self.source,
                       "channel": "phone" if self.source == "phone" else "web", "worker_id": self.worker.id,
                       "started_at": self.started_at, "who": (pb.context.get("buyer_name") or pb.context.get("seller_name")
                                                               or pb.context.get("name") or ""),
                       "providers": {"stt": settings.stt_provider, "llm": settings.talker, "tts": settings.tts_provider}})
        await self.session.start()
        await self._publish_live(force=True)
        log.info("call %s started on %s: %s (agent %s v%s)", self.session.id, self.worker.id, pb.title, m.get("agent_id"), m.get("agent_version"))

    async def on_audio(self, b: bytes):
        await self.session.on_audio(b)
        if time.time() - self._live_t > 3:
            await self._publish_live()

    async def finish(self, reason: str = "user_ended") -> dict | None:
        s = self.session
        if s is None:
            return None
        await s.stop(reason)
        try:
            await self.tts.close()
        except Exception:
            pass
        rec, wav = s.finalize()
        rec.update({"transport": self.transport, "agent_id": self.start_msg.get("agent_id"), "agent_version": self.start_msg.get("agent_version"),
                    "business_id": self.start_msg.get("business_id"), "worker_id": self.worker.id})
        rk, ak = record_key(s.id), audio_key(s.id)
        try:
            await blobs().put(ak, wav)
            await blobs().put(rk, json.dumps(rec, ensure_ascii=False, indent=2).encode())
        except Exception as e:
            log.error("could not store call %s: %s", s.id, e)
            rk = ak = ""
        from app.platform import telemetry
        telemetry.emit_call(rec, self.started_at)                 # trace + metrics, built from the finished call
        self.tap.emit({"type": "call.ended", "reason": reason, "record_key": rk, "audio_key": ak, "turns": len(rec["transcript"]),
                       "duration_s": rec["duration_s"], "mode": rec["mode"]})
        await self.tap.close()
        try:
            await live.drop_call(s.id)
        except Exception:
            pass
        log.info("call %s saved (%.1fs, %d turns)", s.id, rec["duration_s"], len(rec["transcript"]))
        return rec


class CallWorker:
    def __init__(self, worker_id: str | None = None, url: str = "", capacity: int | None = None):
        self.id = worker_id or f"{socket.gethostname().split('.')[0]}-{os.getpid()}"
        self.url, self.capacity = url, settings.worker_capacity if capacity is None else capacity
        self.active: dict[int, CallRun] = {}
        self.reserved = 0
        self.draining = False
        self.started = time.time()
        self.calls_total = 0
        self._hb: asyncio.Task | None = None

    def load(self) -> int:
        return len(self.active) + self.reserved

    def try_reserve(self) -> bool:
        if self.draining or self.load() >= self.capacity:
            return False
        self.reserved += 1
        return True

    def info(self) -> dict:
        return {"id": self.id, "url": self.url, "capacity": self.capacity, "active": len(self.active), "reserved": self.reserved,
                "draining": self.draining, "started": self.started, "calls_total": self.calls_total, "pid": os.getpid()}

    async def heartbeat(self):
        try:
            await live.heartbeat_worker(self.info())
        except Exception as e:
            log.warning("heartbeat failed: %s", e)

    def start_heartbeat(self):
        async def loop():
            while True:
                await self.heartbeat()
                await asyncio.sleep(5)
        self._hb = asyncio.create_task(loop())

    async def serve_browser(self, ws: WebSocket, start: dict, reserved: bool = False):
        """The browser call protocol on an accepted WebSocket. start = the resolved start message."""
        if not reserved and not self.try_reserve():
            await ws.send_text(json.dumps({"type": "error", "code": "busy", "message": "All lines are busy. Try again in a minute."}))
            await ws.close(code=1013)
            return
        lock = asyncio.Lock()

        async def send_json(d):
            async with lock:
                try:
                    await ws.send_text(json.dumps(d, ensure_ascii=False))
                except Exception:
                    pass

        async def send_audio(b):
            async with lock:
                try:
                    await ws.send_bytes(b)
                except Exception:
                    pass

        run = CallRun(self, start, send_json, send_audio, source="simulator" if start.get("source") == "simulator" else "live")
        self.reserved -= 1
        self.active[id(run)] = run
        self.calls_total += 1
        await self.heartbeat()
        reason = "user_ended"
        try:
            await run.start()
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    reason = "disconnected"
                    break
                if msg.get("bytes"):
                    await run.on_audio(msg["bytes"])
                elif msg.get("text"):
                    d = json.loads(msg["text"])
                    if d.get("type") == "end":
                        break
                    await run.session.on_client_msg(d)          # playout reports, ping
        except WebSocketDisconnect:
            reason = "disconnected"
        except Exception as e:
            log.exception("call failed")
            reason = "worker_error"
            await send_json({"type": "error", "code": "call_failed", "message": str(e)[:200]})
        finally:
            # finishing must complete even if the browser is already gone (shield from cancellation)
            rec = await asyncio.shield(asyncio.ensure_future(run.finish(reason)))
            self.active.pop(id(run), None)
            await self.heartbeat()
        if rec:
            await send_json({"type": "call_saved", "call_id": rec["call_id"]})
            if len(rec["transcript"]) >= 2 and reason != "disconnected":
                async for r in bus().results_for(rec["call_id"], RESULT_WAIT_S):
                    if r.get("type") == "done":
                        break
                    await send_json(r)
        try:
            await ws.close()
        except Exception:
            pass

    async def serve_exotel(self, ws: WebSocket, basic_ok: bool = True):
        """A phone call through Exotel's Voicebot applet (the socket is accepted and authenticated). The agent comes
        from the applet's parameters (agent_id, or mode + scenario) or from the number that was called."""
        from app.platform import agents
        from app.platform.router import resolve_start
        from app.telephony.exotel import ExotelBridge
        start, bridge, run, reason = None, None, None, "caller_ended"
        try:
            while start is None:                                   # "connected", then "start"
                m = json.loads(await ws.receive_text())
                if m.get("event") == "start":
                    start = m
            params = {**dict(ws.query_params), **(start["start"].get("custom_parameters") or {})}
            if not basic_ok:
                # Exotel moves the stream URL's query string into start.custom_parameters: the one-call token from
                # /exotel/voicebot is checked here, and it opens only the call it was issued for
                from app.telephony.twilio import check_token
                call = start["start"].get("call_sid") or ""
                if not (params.get("call") == call and check_token(exotel_secret(), call, params.get("token", ""))):
                    log.warning("exotel stream refused: no valid token for call %s (params %s)", call[:10],
                                sorted(k for k in params if k != "token"))
                    return
            to = params.get("to") or start["start"].get("to")
            if not params.get("agent_id") and to:
                params["agent_id"] = await agents.agent_for_number(to)
            msg = await resolve_start({"agent_id": params.get("agent_id"), "mode": params.get("mode", "trainer"),
                                       "scenario": params.get("scenario") or "sunil_angry", "vary": params.get("vary") == "1"})
            if msg is None or not self.try_reserve():
                log.warning("phone call declined (%s)", "unknown agent" if msg is None else "worker full")
                return
            rate = int((start["start"].get("media_format") or {}).get("sample_rate") or 8000)
            bridge = ExotelBridge(ws, rate, start["stream_sid"], settings.tts_sample_rate)
            run = CallRun(self, msg, bridge.send_json, bridge.send_audio, source="phone", transport="exotel")
            self.reserved -= 1
            self.active[id(run)] = run
            self.calls_total += 1
            await run.start()
            bridge.report = run.session.on_client_msg              # mark echoes -> what the caller actually heard
            log.info("phone call %s (%d Hz, call %s)", run.session.id, rate, start["start"].get("call_sid"))
            while True:
                m = json.loads(await ws.receive_text())
                ev = m.get("event")
                if ev == "media":
                    await run.on_audio(bridge.decode_media(m))
                elif ev == "mark":
                    await bridge.on_mark(m)
                elif ev == "stop":
                    break
                if (bridge.hangup or run.session.ended) and bridge.drained():   # the goodbye has finished playing
                    reason = "agent_ended"
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if bridge:
                log.info("exotel call %s audio: %s", run.session.id if run and run.session else "?", bridge.stats())
                await bridge.close()
            if run:
                await asyncio.shield(asyncio.ensure_future(run.finish(reason)))
                self.active.pop(id(run), None)
            try:
                await ws.close()
            except Exception:
                pass

    async def serve_twilio(self, ws: WebSocket):
        """A phone call through Twilio Media Streams (socket accepted). Twilio strips the URL's query string, so the
        agent and the signed token arrive as <Parameter>s on "start"; a missing or bad token ends the stream."""
        from app.platform import agents
        from app.platform.router import resolve_start
        from app.telephony.twilio import TwilioBridge
        start, bridge, run, reason = None, None, None, "caller_ended"
        try:
            while start is None:                                   # "connected", then "start"
                m = json.loads(await ws.receive_text())
                if m.get("event") == "start":
                    start = m
            st = start.get("start") or {}
            params = st.get("customParameters") or {}
            agent_id = params.get("agent_id") or ""
            if not compat_token_ok(agent_id, params.get("token", "")):
                log.warning("twilio stream refused: bad or expired token (call %s)", st.get("callSid"))
                return
            if not agent_id and params.get("to"):
                agent_id = await agents.agent_for_number(params["to"]) or ""
            msg = await resolve_start({"agent_id": agent_id or None, "mode": params.get("mode", "trainer"),
                                       "scenario": params.get("scenario") or "sunil_angry", "vary": params.get("vary") == "1"})
            if msg is None or not self.try_reserve():
                log.warning("phone call declined (%s)", "unknown agent" if msg is None else "worker full")
                return
            sid = start.get("streamSid") or st.get("streamSid")
            bridge = TwilioBridge(ws, sid, settings.tts_sample_rate)
            run = CallRun(self, msg, bridge.send_json, bridge.send_audio, source="phone", transport="twilio")
            self.reserved -= 1
            self.active[id(run)] = run
            self.calls_total += 1
            await run.start()
            bridge.report = run.session.on_client_msg         # mark echoes -> playout truth
            log.info("twilio call %s (call %s)", run.session.id, st.get("callSid"))
            while True:
                m = json.loads(await ws.receive_text())
                ev = m.get("event")
                if ev == "media":
                    if (m.get("media") or {}).get("track", "inbound") == "inbound":
                        await run.on_audio(bridge.decode_media(m))
                elif ev == "mark":
                    await bridge.on_mark(m)
                elif ev == "stop":
                    break
                if (bridge.hangup or run.session.ended) and bridge.drained():   # the goodbye has finished playing
                    reason = "agent_ended"
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if bridge:
                await bridge.close()
            if run:
                await asyncio.shield(asyncio.ensure_future(run.finish(reason)))
                self.active.pop(id(run), None)
            try:
                await ws.close()
            except Exception:
                pass

    async def serve_vonage(self, ws: WebSocket):
        """A phone call through Vonage's websocket connect (socket accepted). The first text frame carries the
        headers we put in the NCCO: the agent and the signed token; a bad token ends the stream at once."""
        from app.platform.router import resolve_start
        from app.telephony.twilio import check_token
        from app.telephony.vonage import VonageBridge, parse_text, secret
        bridge, run, reason = None, None, "caller_ended"
        try:
            hello = {}
            while hello.get("event") != "websocket:connected":
                m = await ws.receive()
                if m.get("type") == "websocket.disconnect":
                    return
                if m.get("text"):
                    hello = parse_text(m["text"])
            agent_id = hello.get("agent_id") or ""
            if not check_token(secret(settings.vonage_private_key), agent_id, hello.get("token", "")):
                log.warning("vonage stream refused: bad or expired token")
                await ws.close(code=4401)
                return
            msg = await resolve_start({"agent_id": agent_id, "mode": hello.get("mode", "trainer"), "vary": hello.get("vary") == "1"})
            if msg is None or not self.try_reserve():
                log.warning("phone call declined (%s)", "unknown agent" if msg is None else "worker full")
                return
            bridge = VonageBridge(ws, "vonage", settings.tts_sample_rate)
            run = CallRun(self, msg, bridge.send_json, bridge.send_audio, source="phone", transport="vonage")
            self.reserved -= 1
            self.active[id(run)] = run
            self.calls_total += 1
            await run.start()
            bridge.report = run.session.on_client_msg          # notify echoes -> playout truth
            log.info("vonage call %s (%s)", run.session.id, hello.get("content-type"))
            while True:
                m = await ws.receive()
                if m.get("type") == "websocket.disconnect":
                    break
                if m.get("bytes"):
                    await run.on_audio(bridge.decode_audio(m["bytes"]))
                elif m.get("text"):
                    await bridge.on_event(parse_text(m["text"]))
                if (bridge.hangup or run.session.ended) and bridge.drained():   # the goodbye has finished playing
                    reason = "agent_ended"
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if bridge:
                await bridge.close()
            if run:
                await asyncio.shield(asyncio.ensure_future(run.finish(reason)))
                self.active.pop(id(run), None)
            try:
                await ws.close(code=1000)                        # ends the connect action: the call hangs up
            except Exception:
                pass

    async def drain(self, timeout_s: float = 900):
        """Stop taking calls; wait for the live ones to end (rolling deploys)."""
        self.draining = True
        await self.heartbeat()
        t = time.time()
        while self.active and time.time() - t < timeout_s:
            await asyncio.sleep(1)


# ------------------------------------------------------------------ ROLE=worker: a standalone worker process
def create_app(worker: CallWorker) -> FastAPI:
    import hmac
    app = FastAPI(title="call worker")

    @app.on_event("startup")
    async def _start():
        from app.platform import db
        await db.init_db()                    # read-only use: resolving a phone number to its agent
        worker.start_heartbeat()

    @app.on_event("shutdown")
    async def _stop():
        await worker.drain(timeout_s=30)

    @app.get("/health")
    async def health():
        return worker.info()

    @app.websocket("/internal/call")
    async def internal_call(ws: WebSocket):
        tok = ws.headers.get("x-internal-token", "")
        if settings.internal_token and not hmac.compare_digest(tok, settings.internal_token):
            await ws.close(code=4401)
            return
        await ws.accept()
        start = json.loads(await ws.receive_text())
        await worker.serve_browser(ws, start)

    @app.websocket("/exotel/ws")
    async def exotel(ws: WebSocket):
        # phone media goes straight to a worker (the provider is pointed at it); control stays with the gateway
        if not settings.exotel_auth:
            await ws.close(code=4401)
            return
        await ws.accept()
        await worker.serve_exotel(ws, basic_ok=exotel_authorized(ws))

    @app.websocket("/vonage/ws")
    async def vonage(ws: WebSocket):
        if not vonage_enabled():
            await ws.close(code=4401)
            return
        await ws.accept()
        await worker.serve_vonage(ws)

    @app.websocket("/twilio/ws")
    async def twilio(ws: WebSocket):
        if not twilio_enabled():
            await ws.close(code=4401)
            return
        await ws.accept()
        await worker.serve_twilio(ws)

    return app


def compat_account() -> dict | None:
    """The configured Twilio-protocol account: SignalWire if set (same protocol, its own API host), else Twilio."""
    if settings.signalwire_space and settings.signalwire_project_id and settings.signalwire_token and settings.signalwire_from:
        return {"name": "signalwire", "api": f"https://{settings.signalwire_space}/api/laml/2010-04-01",
                "sid": settings.signalwire_project_id, "token": settings.signalwire_token, "from": settings.signalwire_from}
    if settings.twilio_account_sid and settings.twilio_auth_token and settings.twilio_from:
        return {"name": "twilio", "api": "https://api.twilio.com/2010-04-01", "sid": settings.twilio_account_sid,
                "token": settings.twilio_auth_token, "from": settings.twilio_from}
    return None


def compat_token_ok(agent_id: str, token: str) -> bool:
    """A stream token signed by either configured Twilio-protocol account (both may be set; PHONE_PROVIDER picks)."""
    from app.telephony.twilio import check_token
    return any(check_token(k, agent_id, token) for k in (settings.signalwire_token, settings.twilio_auth_token) if k)


def twilio_enabled() -> bool:
    """A Twilio-protocol provider (Twilio or SignalWire) is configured: /twilio/* is served."""
    return compat_account() is not None


def vonage_enabled() -> bool:
    return bool(settings.vonage_application_id and settings.vonage_private_key and settings.vonage_from)


def phone_provider() -> str | None:
    """Which provider "Call my phone" uses: PHONE_PROVIDER if set and configured, else the first configured of
    Exotel, Vonage, SignalWire, Twilio."""
    acct = compat_account()
    ok = {"exotel": bool(settings.exotel_api_key and settings.exotel_api_token and settings.exotel_sid
                         and settings.exotel_flow_id and settings.exotel_caller_id and settings.exotel_auth),
          "vonage": vonage_enabled(), "signalwire": bool(acct and acct["name"] == "signalwire"),
          "twilio": bool(settings.twilio_account_sid and settings.twilio_auth_token and settings.twilio_from)}
    if settings.phone_provider in ok:
        return settings.phone_provider if ok[settings.phone_provider] else None
    return next((p for p in ("exotel", "vonage", "signalwire", "twilio") if ok[p]), None)


def exotel_secret() -> str:
    import hashlib
    return hashlib.sha256(("exotel-stream|" + settings.exotel_auth).encode()).hexdigest() if settings.exotel_auth else ""


def exotel_basic_ok(ws: WebSocket) -> bool:
    import base64
    import hmac
    got = ws.headers.get("authorization", "")
    want = "Basic " + base64.b64encode(settings.exotel_auth.encode()).decode() if settings.exotel_auth else ""
    return bool(want) and hmac.compare_digest(got, want)


def exotel_authorized(ws: WebSocket) -> bool:
    """Basic auth (a static applet URL wss://user:pass@host/...) or a one-call token from /exotel/voicebot in the
    query. Exotel itself strips the query: then the token is checked on "start" (serve_exotel(basic_ok=False))."""
    import base64
    import hmac

    from app.telephony.twilio import check_token
    got = ws.headers.get("authorization", "")
    want = "Basic " + base64.b64encode(settings.exotel_auth.encode()).decode() if settings.exotel_auth else ""
    if want and hmac.compare_digest(got, want):
        return True
    q = ws.query_params
    return bool(settings.exotel_auth) and check_token(exotel_secret(), q.get("call", ""), q.get("token", ""))


if __name__ == "__main__":
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8801)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if not settings.redis_url:
        raise SystemExit("a standalone worker needs REDIS_URL (the gateway finds workers in the Redis registry)")
    from app.platform import telemetry
    telemetry.init()                                  # the worker finishes calls, so it exports their traces
    w = CallWorker(url=settings.worker_url or f"ws://{a.host}:{a.port}")
    uvicorn.run(create_app(w), host=a.host, port=a.port, log_level="info")
