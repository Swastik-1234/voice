"""Real-time duplex bench: the production CallSession, driven in real time with REAL speech.

What is real: the call engine (app/pipeline/session.py) unchanged, the Silero VAD on recorded caller speech
(data/asr/real/*.wav, the trainee's own voice), the turn detector, barge-in, endpointing, the reply streaming,
and the wall clock. What is simulated, deliberately and measurably:
  * STT  - emits the clip's words on the audio clock the way a streaming recogniser does: interims ~0.35 s behind
           the speech, a final ~0.3 s after the speech ends (or sooner on Finalize)
  * LLM  - a set time-to-first-token and token rate; records when its stream was closed (cancellation)
  * TTS  - first audio after a set delay, then audio faster than real time; every chunk carries its stream id
           and chunk number in its first samples, so the client knows exactly whose audio it is playing
  * client - a browser model: one-way network delay (+ jitter), a playout buffer, pause / resume / clear, and an
           exact log of which stream's audio was audible when. The caller "hears" only what it plays.
  * mic  - background noise + the scheduled clip (+ optional residual echo of what the client is playing)

Scenarios return numbers; tests/test_realtime.py asserts on them.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

from app.config import ROOT, settings
from app.providers.base import LLM, STTStream, TTS, TTSStream, TranscriptEvent

SR = 16000
FRAME = 512                                   # 32 ms mic frames, like the browser worklet
TTS_SR = settings.tts_sample_rate
CLIPS = ROOT / "data" / "asr" / "real"
TEXTS = {d["id"]: d["text"] for d in json.loads((CLIPS / "sentences.json").read_text())}


def clip(cid: str) -> tuple[np.ndarray, float, float]:
    """(int16 samples, speech start s, speech end s) of a recorded caller sentence; speech bounds from Silero."""
    from app.pipeline.vad import SileroVAD
    x, sr = sf.read(CLIPS / f"{cid}.wav", dtype="int16")
    assert sr == SR
    v = SileroVAD()
    p = v.process(x.tobytes())
    sp = [k for k, q in enumerate(p) if q >= 0.5]
    return x, sp[0] * FRAME / SR, (sp[-1] + 1) * FRAME / SR


# ------------------------------------------------------------------ STT
@dataclass
class Utterance:
    text: str
    start: float                     # audio-clock seconds where the speech starts / ends
    end: float
    words: list = field(default_factory=list)
    emitted: int = 0                 # words already sent (interim)
    emitted_final: int = 0           # words already closed in a final segment
    final: bool = False


class ScriptedSTT(STTStream):
    # calibrated on a live call (2026-12-02, Deepgram nova-3, browser over a tunnel): the final transcript arrived a
    # median 541 ms (p90 603) after the caller's last voice; Finalize is sent at 128 ms of silence
    INTERIM_LAG, FINAL_LAG, FLUSH_LAG = 0.35, 0.55, 0.41

    def __init__(self, on_event, keyterms=None, bench=None):
        super().__init__(on_event)
        self.bench, self.samples, self.finalize_at = bench, 0, None
        self.bench.stt = self

    async def start(self): ...

    async def send_audio(self, pcm16: bytes):
        """Deepgram-like segments: interims trail the speech; a final closes the segment at the end of the speech
        or, on Finalize, at what has been heard so far (the rest of the utterance becomes the next segment)."""
        self.samples += len(pcm16) // 2
        t = self.samples / SR
        for u in self.bench.utterances:
            if u.final or t < u.start + self.INTERIM_LAG:
                continue
            heard = [w for w in u.words[u.emitted_final:] if w["end"] <= t - self.INTERIM_LAG + 0.05]
            rest = u.words[u.emitted_final:]
            # Finalize (Deepgram) flushes ALL audio received so far, ~150 ms later: every word already spoken
            flushed = [w for w in rest if self.finalize_at is not None and w["end"] <= self.finalize_at]
            if t >= u.end + self.FINAL_LAG or (self.finalize_at is not None and t >= self.finalize_at + self.FLUSH_LAG and flushed):
                seg = rest if t >= u.end + self.FINAL_LAG else flushed
                self.finalize_at = None
                u.emitted_final += len(seg)
                u.emitted = u.emitted_final
                u.final = u.emitted_final >= len(u.words)
                if seg:
                    await self.on_event(TranscriptEvent(" ".join(w["punctuated_word"] for w in seg), True, u.final, 0.95,
                                                        [dict(w) for w in seg]))
                continue
            if len(heard) > u.emitted - u.emitted_final:
                u.emitted = u.emitted_final + len(heard)
                await self.on_event(TranscriptEvent(" ".join(w["punctuated_word"] for w in heard), False, False, 0.9,
                                                    [dict(w) for w in heard]))

    async def finalize(self):
        self.finalize_at = self.samples / SR

    async def close(self): ...


# ------------------------------------------------------------------ LLM
class ScriptedLLM(LLM):
    def __init__(self, reply_fn, ttft_s: float = 0.30, tok_per_s: float = 60.0):
        self.reply_fn, self.ttft_s, self.tok_per_s = reply_fn, ttft_s, tok_per_s
        self.calls, self.closed_at, self.opened_at = [], [], []

    async def stream(self, messages, **kw):
        self.calls.append(messages)
        self.opened_at.append(time.monotonic())
        try:
            await asyncio.sleep(self.ttft_s)
            for w in self.reply_fn(messages).split(" "):
                yield w + " "
                await asyncio.sleep(1 / self.tok_per_s)
        finally:
            self.closed_at.append(time.monotonic())     # the stream was released (finished or cancelled)

    async def complete_json(self, messages, **kw):
        return {}


# ------------------------------------------------------------------ TTS
CHARS_PER_S = 14.0                           # Hindi speech, Bulbul pace 1.0


class PacedTTSStream(TTSStream):
    def __init__(self, sid: int, ttfb_s: float, speed: float, chunk_s: float = 0.1):
        self.sid, self.ttfb_s, self.speed, self.chunk_s = sid, ttfb_s, speed, chunk_s
        self.text, self.ended, self.cancelled = "", False, False
        self.produced_s, self.first_push = 0.0, None
        self.changed = asyncio.Event()

    async def push_text(self, text: str):
        self.text += text
        self.changed.set()

    async def end_text(self):
        self.ended = True
        self.changed.set()

    def total_s(self) -> float:
        return len(self.text) / CHARS_PER_S

    async def audio(self):
        while not self.text and not self.ended and not self.cancelled:   # a real TTS can't speak before it has text
            self.changed.clear()
            await self.changed.wait()
        await asyncio.sleep(self.ttfb_s)                                  # first audio: ttfb after the first push
        n = 0
        while not self.cancelled:
            if self.produced_s + 1e-6 < self.total_s():
                dur = min(self.chunk_s, self.total_s() - self.produced_s)
                k = max(4, int(dur * TTS_SR))
                t = np.arange(k) / TTS_SR
                x = (2500 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.int16)
                x[0], x[1] = 30000 + self.sid, n       # watermark: whose audio, which chunk
                n += 1
                self.produced_s += k / TTS_SR
                await asyncio.sleep(dur / self.speed)
                yield x.tobytes()
            elif self.ended:
                return
            else:
                self.changed.clear()
                await self.changed.wait()

    async def cancel(self):
        self.cancelled = True
        self.changed.set()

    def spoken_text_until(self, seconds: float) -> str:
        return self.text[: int(max(0.0, seconds) * CHARS_PER_S)]


class PacedTTS(TTS):
    def __init__(self, ttfb_s: float = 0.18, speed: float = 4.0):
        self.ttfb_s, self.speed, self.streams = ttfb_s, speed, []
        self.pace = 1.0

    async def new_stream(self, voice_id, language="hi", pace=None):
        s = PacedTTSStream(len(self.streams) + 1, self.ttfb_s, self.speed)
        self.streams.append(s)
        return s


# ------------------------------------------------------------------ client (browser model)
class SimClient:
    """The browser client's playout logic (web/playout.js), in Python: arrival + network delay, a playout buffer,
    pause / resume / clear by audio generation, and playout reports back to the server (as the real client sends)."""
    TICK = 0.005

    def __init__(self, bench, net_delay_s: float = 0.03, jitter_s: float = 0.0, preroll_s: float = 0.05, protocol: bool = True):
        self.b, self.net, self.jitter, self.preroll, self.protocol = bench, net_delay_s, jitter_s, preroll_s, protocol
        self.queue: list[list] = []              # [ready_at, samples, sid, chunk_no, seg]
        self.paused = False
        self.msgs: list[tuple[float, dict]] = []
        self.heard: list[tuple[float, int, int]] = []   # (time audible, stream id, samples) per tick
        self.cleared_at: list[float] = []
        self.stale: list[tuple[float, int]] = []    # audio of a cleared reply that still played after the clear
        self.dead: set[int] = set()
        self.underruns = 0
        self.playing_sid = None
        self.cur = None
        self.offset = 0
        self.gen, self.min_gen, self.seg = 0, 0, None
        self.seg_played: dict[int, int] = {}       # seg -> samples played
        self.seg_started: set[int] = set()
        self.dropped_late = 0
        self.rtt_ms = None
        self._last_report = 0.0
        self.playing_seg = None

    async def _to_server(self, d: dict):
        await asyncio.sleep(self.net + random.uniform(0, self.jitter))
        if not self.b.done:
            await self.b.s.on_client_msg(d)

    def report(self, seg: int, state: str, **kw):
        if not self.protocol or seg is None:
            return
        d = {"type": "playout", "seg": seg, "gen": self.gen, "played_ms": 1000 * self.seg_played.get(seg, 0) / TTS_SR,
             "state": state, "rtt_ms": self.rtt_ms, **kw}
        asyncio.get_running_loop().create_task(self._to_server(d))

    # a WebSocket send returns at once and the bytes arrive one network delay later, in order: the session must
    # never be blocked by the network (an earlier version of this bench slept inside send and inflated every number)
    def _post(self, kind: str, payload):
        if not hasattr(self, "_wire"):
            self._wire, self._last_at = asyncio.Queue(), 0.0
            asyncio.get_running_loop().create_task(self._deliver())
        at = max(self._last_at, time.monotonic() + self.net + random.uniform(0, self.jitter))
        self._last_at = at
        self._wire.put_nowait((at, kind, payload))

    async def _deliver(self):
        while not self.b.done:
            at, kind, payload = await self._wire.get()
            await asyncio.sleep(max(0.0, at - time.monotonic()))
            await (self._on_json(payload) if kind == "json" else self._on_audio(payload))

    async def send_json(self, d: dict):
        self._post("json", d)

    async def send_audio(self, b: bytes):
        self._post("audio", b)

    async def _on_json(self, d: dict):
        t = self.b.t()
        self.msgs.append((t, d))
        ty = d.get("type")
        if ty == "pause":
            self.paused = True
            self.report(self.playing_seg, "paused")
        elif ty == "resume":
            self.paused = False
        elif ty == "seg":
            self.gen, self.seg = d["gen"], d["seg"]
        elif ty == "pong":
            self.rtt_ms = (time.monotonic() - d["c"]) * 1000
        elif ty == "clear":
            self.cleared_at.append(t)
            for q in self.queue:
                self.dead.add(q[2])
            if self.cur:
                self.dead.add(self.cur[2])
            cut = self.cur[4] if self.cur else (self.queue[0][4] if self.queue else self.playing_seg)
            self.queue, self.cur, self.paused = [], None, False
            if self.protocol:
                self.min_gen = d.get("gen", self.gen)
            self.report(cut, "cleared")

    async def _on_audio(self, b: bytes):
        x = np.frombuffer(b, np.int16)
        sid = int(x[0]) - 30000 if x[0] >= 30000 else 0        # 0 = filler / nudge (not from a bench stream)
        if self.protocol and self.gen < self.min_gen:
            self.dropped_late += 1                             # arrived tagged with a cleared generation
            return
        t_arrive = self.b.t()
        start_gap = not self.queue and self.cur is None
        self.queue.append([t_arrive + (self.preroll if start_gap else 0.0), x, sid, int(x[1]) if sid else 0, self.seg])

    async def pinger(self):
        while not self.b.done and self.protocol:
            asyncio.get_running_loop().create_task(self._to_server({"type": "ping", "c": time.monotonic()}))
            await asyncio.sleep(1.0)

    async def run(self):
        pg = asyncio.create_task(self.pinger())
        while not self.b.done:
            await asyncio.sleep(self.TICK)
            t = self.b.t()
            if self.paused:
                continue
            need = int(self.TICK * TTS_SR)
            while need > 0:
                if self.cur is None:
                    if not self.queue or self.queue[0][0] > t:
                        if self.playing_sid is not None and self.queue and self.queue[0][0] > t:
                            self.underruns += 1
                        if not self.queue and self.playing_seg is not None:
                            self.report(self.playing_seg, "done")
                            self.playing_seg = None
                        self.playing_sid = None if not self.queue else self.playing_sid
                        break
                    self.cur, self.offset = self.queue.pop(0), 0
                ready, x, sid, n, seg = self.cur
                if seg not in self.seg_started:
                    self.seg_started.add(seg)
                    self.report(seg, "playing", audible_in_ms=0)
                take = min(need, len(x) - self.offset)
                if sid in self.dead:
                    self.stale.append((t, sid))
                self.heard.append((t, sid, take))
                self.seg_played[seg] = self.seg_played.get(seg, 0) + take
                self.playing_sid, self.playing_seg = sid, seg
                self.offset += take
                need -= take
                if self.offset >= len(x):
                    self.cur = None
            if self.playing_seg is not None and t - self._last_report > 0.25:
                self._last_report = t
                self.report(self.playing_seg, "playing")
        pg.cancel()

    def audible_s(self, sid: int, until: float | None = None) -> float:
        return sum(n for t, s, n in self.heard if s == sid and (until is None or t <= until)) / TTS_SR

    def first_audible(self, sid: int) -> float | None:
        return next((t for t, s, _ in self.heard if s == sid), None)

    def last_audible(self, sid: int) -> float | None:
        ts = [t for t, s, _ in self.heard if s == sid]
        return ts[-1] if ts else None

    def first_msg(self, ty: str, after: float = 0.0) -> float | None:
        return next((t for t, d in self.msgs if d.get("type") == ty and t >= after), None)


# ------------------------------------------------------------------ the bench
class Bench:
    def __init__(self, mode="buyer_qualification", scenario="PVC Pipe", reply_fn=None, llm_ttft_s=0.3, tts_ttfb_s=0.18,
                 net_delay_s=0.03, jitter_s=0.0, preroll_s=0.05, echo_db: float | None = None, noise_rms: float = 60.0,
                 protocol: bool = True,
                 plan: dict | None = None, opening: str | None = None):
        from app.agent.playbooks import make_playbook
        from app.pipeline.session import CallSession
        self.t0 = time.monotonic()
        self.done = False
        self.utterances: list[Utterance] = []
        self.mic_events: list[tuple[float, np.ndarray]] = []   # (audio-clock start, samples)
        self.noise_rms, self.echo_db = noise_rms, echo_db
        self.client = SimClient(self, net_delay_s, jitter_s, preroll_s, protocol)
        self.llm = ScriptedLLM(reply_fn or (lambda m: "जी, समझ गई। आपको कितने पीस चाहिए और किस शहर में डिलीवरी चाहिए?"), llm_ttft_s)
        self.tts = PacedTTS(tts_ttfb_s)
        self.stt = None
        pb = make_playbook(mode, scenario)
        if plan:
            pb.plan = {**pb.plan, **plan}
        if opening is not None:
            pb.opening = opening
        self.s = CallSession(pb, lambda cb, keyterms=None: ScriptedSTT(cb, keyterms, bench=self), self.tts, self.llm,
                             self.client.send_json, self.client.send_audio, state_llm=None)
        self.mic_samples = 0
        self._rng = np.random.default_rng(7)

    def t(self) -> float:
        return time.monotonic() - self.t0

    def audio_t(self) -> float:
        return self.mic_samples / SR

    def say(self, cid: str, at_audio_s: float, text: str | None = None, gain: float = 1.0, cut: tuple | None = None) -> Utterance:
        """Schedule a recorded sentence on the mic: its speech starts at audio-clock `at_audio_s`."""
        x, s0, s1 = clip(cid)
        if cut:                                      # a slice of the clip (e.g. the first word only)
            a, b = int(cut[0] * SR), int(cut[1] * SR)
            x, s0, s1 = x[a:b], max(0.0, s0 - cut[0]), min(cut[1], s1) - cut[0]
        x = np.clip(x.astype(np.float32) * gain, -32768, 32767).astype(np.int16)
        start = at_audio_s - s0
        self.mic_events.append((start, x))
        text = text or TEXTS[cid]
        toks = text.split()
        span = s1 - s0
        weights = np.array([len(w) for w in toks], float)
        edges = np.concatenate([[0], np.cumsum(weights) / weights.sum()]) * span + at_audio_s
        words = [{"word": w.strip("।,?.!").lower(), "punctuated_word": w, "start": float(edges[i]),
                  "end": float(edges[i + 1]), "confidence": 0.93} for i, w in enumerate(toks)]
        u = Utterance(text, at_audio_s, at_audio_s + span, words)
        self.utterances.append(u)
        return u

    def burst(self, at_audio_s: float, dur_s: float = 0.25, rms: float = 2500):
        """A cough / bang: broadband, loud, no words."""
        k = int(dur_s * SR)
        env = np.hanning(k)
        x = (self._rng.normal(0, rms * 1.6, k) * env).astype(np.int16)
        self.mic_events.append((at_audio_s, x))

    def _mic_frame(self) -> bytes:
        a = self.mic_samples
        f = self._rng.normal(0, self.noise_rms, FRAME)
        for start, x in self.mic_events:
            i0 = int(start * SR)
            lo, hi = max(a, i0), min(a + FRAME, i0 + len(x))
            if lo < hi:
                f[lo - a: hi - a] += x[lo - i0: hi - i0]
        if self.echo_db is not None and self.client.playing_sid is not None:
            # the agent's voice leaking from the caller's speakers into their mic (what AEC leaves on a laptop or
            # a speakerphone): real SPEECH, so the VAD fires on it like it does on a real call
            if not hasattr(self, "_echo"):
                parts = []
                for c in ("m03", "r02", "m05", "r01"):             # speech only: echo starts with the first syllable
                    x, a, b2 = clip(c)
                    parts.append(x[int(a * SR): int(b2 * SR)])
                self._echo = np.concatenate(parts).astype(np.float32)
                self._echo_pos = 0
            k = self._echo_pos % (len(self._echo) - FRAME)
            f += self._echo[k:k + FRAME] * 10 ** (self.echo_db / 20)
            self._echo_pos += FRAME
        self.mic_samples += FRAME
        return np.clip(f, -32768, 32767).astype(np.int16).tobytes()

    async def _mic(self, until_s: float):
        self.mic_t0 = self.t()
        t_next = time.monotonic()
        while self.audio_t() < until_s and not self.done:
            await self.s.on_audio(self._mic_frame())
            t_next += FRAME / SR
            await asyncio.sleep(max(0.0, t_next - time.monotonic()))

    async def run(self, seconds: float, script=None):
        """Run the call for `seconds` of real time. script(bench) is awaited alongside (to react to events)."""
        cl = asyncio.create_task(self.client.run())
        await self.s.start()
        tasks = [asyncio.create_task(self._mic(seconds))]
        if script:
            tasks.append(asyncio.create_task(script(self)))
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), seconds + 10)
        finally:
            self.done = True
            await self.s.stop()
            await asyncio.sleep(0.05)
            cl.cancel()

    # ------------------------------------------------------------------ helpers for scenarios
    def sid(self, text_prefix: str) -> int | None:
        """Id of the TTS stream whose text starts with this (opening, a reply...): fillers and nudges are also
        synthesised as streams at call start, so stream numbers alone say nothing."""
        key = text_prefix.strip()[8:30]
        return next((st.sid for st in self.tts.streams if key in st.text), None)

    def audio_to_wall(self, audio_s: float) -> float:
        """Bench wall time at which mic audio-clock second `audio_s` was sent (the mic runs in real time)."""
        return self.mic_t0 + audio_s

    async def wait_for(self, cond, timeout_s: float = 15.0, poll_s: float = 0.01) -> bool:
        t = time.monotonic()
        while time.monotonic() - t < timeout_s:
            if cond():
                return True
            await asyncio.sleep(poll_s)
        return False
