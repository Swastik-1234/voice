"""LiveKit (WebRTC) transport: the agent joins a LiveKit room as a participant and runs the same CallSession.

Why: browser calls over our WebSocket carry raw PCM over TCP (~256 kbit/s each way; one lost packet stalls everything
behind it). WebRTC carries Opus over UDP (~32 kbit/s) with a jitter buffer, loss concealment and the browser's echo
cancellation, with ICE falling back to TCP (port 7881) on networks that block UDP.

Room protocol
  caller (browser)  publishes its microphone; sends {"type": "end"} on topic "asha" to hang up
  agent  ("asha")   subscribes to the caller's audio (resampled to 16 kHz mono by the SDK), publishes its voice as an
                    audio track, and sends the session's UI messages (transcripts, lead, events, scorecard) as JSON on
                    topic "asha", the same messages the WebSocket client receives
Barge-in: a soft pause stops feeding the voice track (at most QUEUE_MS already queued keeps playing); "clear" drops the
local buffer and the SDK's queue at once.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time

import numpy as np

from app.telephony.line import Resampler

log = logging.getLogger("livekit")
TOPIC = "asha"
OUT_RATE = 24000                    # the agent's voice track
FRAME_MS = 20
ON_AIR_PEAK = 500                   # int16 peak that counts as voice (the TTS lead-in is trimmed, so this is the reply)
QUEUE_MS = 200                      # audio queued in the SDK ahead of the network: what still plays after a pause
AUDIO_ONLY = {"seg", "pause", "resume", "clear", "agent_hangup"}


def access_token(api_key: str, api_secret: str, room: str, identity: str, name: str = "", ttl_s: int = 900,
                 agent: bool = False) -> str:
    from datetime import timedelta

    from livekit import api
    grants = api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True, can_publish_data=True)
    t = (api.AccessToken(api_key, api_secret).with_identity(identity).with_name(name or identity)
         .with_grants(grants).with_ttl(timedelta(seconds=ttl_s)))
    if agent:
        t = t.with_kind("agent")
    return t.to_jwt()


class LiveKitBridge:
    """CallSession's send_json/send_audio over a LiveKit room (agent side)."""

    def __init__(self, room, source, agent_rate: int):
        self.room, self.source = room, source
        self.resample = Resampler(agent_rate, OUT_RATE)
        self.buf = bytearray()
        self.paused = False
        self.hangup = False
        self.closed = False
        self.sent_ms = 0.0
        self.frame_bytes = OUT_RATE * 2 * FRAME_MS // 1000
        self.report = None              # the session's on_client_msg: the caller's playout reports and pings
        self.pending_seg: dict | None = None   # a reply segment whose first audible frame has not gone out yet
        self._feeder = asyncio.create_task(self._feed())

    async def send_audio(self, pcm: bytes):
        self.buf += self.resample(pcm)

    async def send_json(self, d: dict):
        kind = d.get("type")
        if kind == "seg":
            self.pending_seg = {"seg": d.get("seg"), "gen": d.get("gen")}
        if kind == "pause":
            self.paused = True
        elif kind == "resume":
            self.paused = False
        elif kind == "clear":
            self.pending_seg = None
            self.buf.clear()
            self.paused = False
            try:
                self.source.clear_queue()
            except Exception:
                pass
        elif kind == "agent_hangup":
            self.hangup = True
        if kind not in AUDIO_ONLY or kind == "agent_hangup":
            await self.publish(d)

    async def publish(self, d: dict):
        try:
            await self.room.local_participant.publish_data(json.dumps(d, ensure_ascii=False), reliable=True, topic=TOPIC)
        except Exception as e:
            log.debug("data publish failed: %s", e)

    async def _feed(self):
        """Real-time feeder: capture_frame waits while the SDK queue is full, which paces the voice."""
        from livekit import rtc
        silence = 0
        while not self.closed:
            if self.paused or len(self.buf) < self.frame_bytes:
                if self.buf and not self.paused and silence > 3:   # the tail of a reply: pad and send it
                    self.buf += b"\x00" * (self.frame_bytes - len(self.buf))
                else:
                    silence += 1
                    await asyncio.sleep(FRAME_MS / 1000)
                    continue
            silence = 0
            chunk = bytes(self.buf[:self.frame_bytes])
            del self.buf[:self.frame_bytes]
            n = len(chunk) // 2
            if self.pending_seg and np.abs(np.frombuffer(chunk, np.int16)).max() > ON_AIR_PEAK:
                # the reply's first audible frame enters the track now: the browser matches this marker to the
                # first sound it hears after it and reports when the caller heard the reply (client_v2v_ms)
                mark, self.pending_seg = self.pending_seg, None
                asyncio.ensure_future(self.publish({"type": "seg_on_air", **mark}))
            try:
                await self.source.capture_frame(rtc.AudioFrame(chunk, OUT_RATE, 1, n))
                self.sent_ms += FRAME_MS
            except Exception as e:
                log.debug("capture failed: %s", e)
                await asyncio.sleep(FRAME_MS / 1000)

    def drained(self) -> bool:
        return not self.buf

    async def close(self):
        self.closed = True
        self._feeder.cancel()


def to_pcm16(frame) -> bytes:
    """An SDK AudioFrame (int16, mono after resampling) -> raw bytes."""
    data = frame.data
    return bytes(data) if not isinstance(data, np.ndarray) else data.astype(np.int16).tobytes()


PREWARM_IDLE_S = 90.0                # a pre-warmed room nobody starts is released after this


async def run_agent(worker, url: str, token: str, start: dict, caller_identity: str, max_wait_s: float = 30.0,
                    prewarm: bool = False):
    """Join the room as the agent, wait for the caller, run the call to its end. Returns the saved record or None.

    prewarm: the browser joined BEFORE the user pressed Start (connection, ICE and DTLS already done in the background);
    the agent says {"type": "agent_ready"} and waits for {"type": "begin"}, so Start costs no network setup at all."""
    from livekit import rtc

    from app.config import settings
    from app.platform.worker import CallRun
    room = rtc.Room()
    caller_audio: asyncio.Queue = asyncio.Queue()
    ended = asyncio.Event()            # the call is over (caller pressed End, hung up, or left)
    begin = asyncio.Event()            # prewarm: the caller pressed Start
    left = asyncio.Event()             # the caller left the room: nobody is waiting for the scorecard
    bridge: LiveKitBridge | None = None

    def on_track(track, publication, participant):
        if track.kind == rtc.TrackKind.KIND_AUDIO and participant.identity == caller_identity:
            async def pump():
                stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1)
                async for ev in stream:
                    caller_audio.put_nowait(to_pcm16(ev.frame))
            asyncio.ensure_future(pump())

    def on_data(packet):
        try:
            d = json.loads(packet.data)
        except Exception:
            return
        if packet.topic == TOPIC and d.get("type") == "end":
            ended.set()
        elif packet.topic == TOPIC and d.get("type") == "begin":
            begin.set()
        elif packet.topic == TOPIC and d.get("type") in ("playout", "ping") and bridge and bridge.report:
            asyncio.ensure_future(bridge.report(d))       # what the caller heard, and the round trip

    room.on("track_subscribed", on_track)
    room.on("data_received", on_data)
    def on_left(p):
        if p.identity == caller_identity:
            left.set()
            ended.set()
    room.on("participant_disconnected", on_left)
    room.on("disconnected", lambda *a: ended.set())
    await room.connect(url, token)
    source = rtc.AudioSource(OUT_RATE, 1, queue_size_ms=QUEUE_MS)
    track = rtc.LocalAudioTrack.create_audio_track("asha-voice", source)
    await room.local_participant.publish_track(
        track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
    bridge = LiveKitBridge(room, source, settings.tts_sample_rate)
    t0 = time.time()
    while caller_identity not in {p.identity for p in room.remote_participants.values()}:
        if time.time() - t0 > max_wait_s or ended.is_set():
            log.warning("livekit: caller never joined %s", start.get("agent_id"))
            await bridge.close()
            await room.disconnect()
            worker.reserved = max(0, worker.reserved - 1)
            return None
        await asyncio.sleep(0.1)
    if prewarm:
        # repeated until Start: one message sent before the caller's data channel is open is lost for good, and on a
        # lossy line that left 5 of 6 lab calls waiting 60 s for a line that was ready (netlab, 2026-12-07)
        async def announce():
            while not (begin.is_set() or ended.is_set()):
                try:
                    await bridge.publish({"type": "agent_ready"})
                except Exception:
                    pass
                await asyncio.sleep(1.0)
        announcer = asyncio.ensure_future(announce())
        try:
            await asyncio.wait_for(asyncio.wait([asyncio.ensure_future(begin.wait()), asyncio.ensure_future(ended.wait())],
                                                return_when=asyncio.FIRST_COMPLETED), PREWARM_IDLE_S)
        except asyncio.TimeoutError:
            pass
        announcer.cancel()
        if not begin.is_set():
            log.info("livekit: pre-warmed room %s released (not started)", room.name)
            await bridge.close()
            await room.disconnect()
            worker.reserved = max(0, worker.reserved - 1)
            return None
    run = CallRun(worker, start, bridge.send_json, bridge.send_audio, source="live", transport="livekit")
    worker.reserved -= 1
    worker.active[id(run)] = run
    worker.calls_total += 1
    reason, rec = "user_ended", None
    try:
        await run.start()
        bridge.report = run.session.on_client_msg
        log.info("livekit call %s in room %s", run.session.id, room.name)
        while not ended.is_set():
            try:
                pcm = await asyncio.wait_for(caller_audio.get(), 0.1)
                await run.on_audio(pcm)
            except asyncio.TimeoutError:
                pass
            if (bridge.hangup or run.session.ended) and bridge.drained():
                await asyncio.sleep(QUEUE_MS / 1000)          # let the goodbye's last frames play
                reason = "agent_ended"
                break
        if left.is_set() and reason == "user_ended":
            reason = "disconnected"
    except Exception:
        log.exception("livekit call failed")
        reason = "worker_error"
    finally:
        rec = await asyncio.shield(asyncio.ensure_future(run.finish(reason)))
        worker.active.pop(id(run), None)
        if rec:
            await bridge.publish({"type": "call_saved", "call_id": rec["call_id"]})
            if len(rec["transcript"]) >= 2 and reason != "disconnected":
                from app.platform.bus import bus
                from app.platform.worker import RESULT_WAIT_S
                async for r in bus().results_for(rec["call_id"], RESULT_WAIT_S):     # scorecard + audit, as on the WS
                    if r.get("type") == "done" or left.is_set():
                        break
                    await bridge.publish(r)
        await bridge.close()
        await asyncio.sleep(0.3)                              # deliver the last data packets
        await room.disconnect()
    return rec
