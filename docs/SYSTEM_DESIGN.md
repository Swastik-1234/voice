# System design: Hinglish voice role-play trainer and sales voice agent

This document describes the system as built: every process, data path, state machine, threshold and failure mode,
with the measurement that justified each decision. Paths are relative to the repository root. Numbers marked
*measured* come from `docs/RESULTS.md`, live call logs in `data/calls/`, or the simulation harnesses.

---

## 0. What the system is

One real-time voice engine runs three **modes**:

| Mode | AI plays | Human plays | Goal | Output |
|---|---|---|---|---|
| `trainer` (the product) | One of 5 suppliers with hidden state | Sales trainee | Trainee pitches the Basic Monthly plan and books a meeting | Weighted, evidence-backed scorecard + hidden-info reveal |
| `seller_pitch` | IndiaMART sales executive (a model call) | Supplier | Book a meeting | Scorecard of the AI |
| `buyer_qualification` | IndiaMART caller (VANI-style) | Buyer | Verified requirement (product, specs, qty+unit, city, timeline) | Structured lead + post-call audit |

…and two **deployment profiles** (`app/config.py`, `PROFILE=offline`):

| Profile | STT | LLM | TTS | Network |
|---|---|---|---|---|
| cloud (default) | Deepgram nova-3, `language=hi`, streaming | Sarvam-105b → Groq Qwen3 → Groq gpt-oss (fallback chain) | Sarvam Bulbul v3 → Kokoro (fallback) | Internet |
| offline | Our fine-tuned Whisper-turbo (MLX) | Qwen3-4B 4-bit + our SFT LoRA (MLX server) | Kokoro-82M Hindi | None |

Design principle: **vendor models are swappable parts; everything that decides how a call *feels* (turn-taking,
barge-in, audio shaping) and whether the data is *right* (grounding, guards, audit, evaluation) is ours, measured,
and trained where it pays.**

---

## 1. Topology

```
┌──────────────────────────────── Browser (Chrome) ────────────────────────────────┐
│ getUserMedia (echoCancellation, noiseSuppression, autoGainControl)               │
│ AudioWorklet → 16 kHz mono PCM16, 512-sample (32 ms) frames ──────────┐          │
│ Playback: AudioContext, PCM16 24 kHz buffers scheduled back-to-back   │          │
│   clear  → stop all sources      pause → ctx.suspend()   resume → ctx.resume()   │
│ Console SPA: web/index.html, app.js, style.css (practice call, library, …)      │
└───────────────────────────────────────────────────────┬──────────┬──────────────┘
                                   WebSocket /ws (binary audio + JSON events)     │ HTTP /api/*
┌───────────────────────────────────────────────────────▼──────────▼──────────────┐
│ app.server  (FastAPI + uvicorn, :8765)  one asyncio event loop                   │
│   • /ws → one CallSession per connection (app/pipeline/session.py)               │
│   • startup: preload Silero VAD + turn model, probe every LLM provider           │
│   • post-call task (shielded): scorecard → audit → save                          │
│   • console API (app/console_api.py): calls, audio, analytics, quality, control  │
└──────┬───────────────┬─────────────────┬────────────────┬───────────────────────┘
       │ WSS           │ HTTPS (OpenAI-  │ WSS            │ HTTPS
       ▼               ▼  compatible)    ▼                ▼
   Deepgram        Sarvam / Groq     Sarvam Bulbul    Deepgram batch (rescue, audit)
   streaming STT   chat completions  streaming TTS

Offline profile adds local services instead of the cloud ones:
   app.local_llm_server :8081  (MLX, single scheduler thread, Qwen3-4B + LoRA)
   app.local_tts_server :8082  (Kokoro-82M on CPU, separate process)
   app.server :8766 PROFILE=offline (Whisper-MLX in-process)
```

**Why separate processes offline:** PyTorch (Kokoro) and MLX (Whisper, LLM) segfault when loaded into one process on
macOS (OpenMP/Metal conflict); MLX compute streams are per-thread, so the LLM server owns MLX on one thread.

---

## 2. Wire protocol (`/ws`)

Client → server: first a JSON `{"mode", "scenario", "source"}`; then binary PCM16 16 kHz frames; `{"type":"end"}`.

Server → client:

| Message | Meaning |
|---|---|
| `ready {call_id, mode, title, ai_role, slots}` | Session created |
| `state listening│thinking│speaking` | Agent state machine (§4) |
| `user_partial`, `user_final {text, confidence}`, `user_retract` | Live transcript; retract = a premature turn was undone |
| binary PCM16 24 kHz | Agent audio, streamed as synthesised |
| `clear` / `pause` / `resume` | Barge-in control (§6) |
| `agent_text {text, interrupted}` | What the caller actually heard |
| `slots`, `metrics`, `event` | Live state, per-turn latency, events (barge_in, soft_pause, guard_ungrounded…) |
| `agent_hangup`, `call_saved`, `scorecard`, `audit` | End of call and post-call results |

---

## 3. Clocks and timelines

Everything is stamped on **one wall clock**: call time `now() = monotonic − t0`. Each 32 ms VAD frame is stamped
by arrival and back-dated within its chunk (counting samples drifts when the sender is slightly off real time).
STT word timestamps are on the *audio* clock (seconds of audio sent); Deepgram reconnects add a `time_offset` so
the audio clock stays continuous. Server-side **playback accounting**: `play_start` / `play_end` advance by the
duration of each PCM chunk sent; the reply is "played" when `now ≥ play_end`. During a soft pause the timeline
is frozen and shifted on resume (§6).

---

## 4. CallSession: the per-call engine (`app/pipeline/session.py`)

### 4.1 State machine
```
            commit turn                 first audio chunk           all audio played
listening ─────────────► thinking ─────────────────────► speaking ────────────────► listening
    ▲                       │ caller keeps talking            │ confirmed barge-in
    │                       │ (premature endpoint, undo once) │ (stop TTS, keep only heard words)
    └───────────────────────┴─────────────────────────────────┘
```
A 40 ms `_tick` loop drives end-of-turn decisions, rescue, soft-pause timeouts and the speaking→listening transition.

### 4.2 Audio in: per frame
1. **Recorder**: caller channel stored by arrival time (stereo WAV at save: L = caller, R = agent).
2. **Deepgram stream**: frame forwarded as-is.
3. **Frame RMS**: one value per 32 ms on the audio clock: used for loudness gates.
4. **Silero VAD** (ONNX, local, ~1 ms/frame): p ≥ 0.5 → speech. `in_speech` after 96 ms of speech; ends after
   200 ms of silence. Speech segments are kept (`user_segments`).
5. On speech end while listening → **send Deepgram `Finalize`** immediately (flush short answers; §4.4).
6. Soft-pause and barge-in checks (§6).

### 4.3 Speech-to-text (Deepgram nova-3)
Parameters (`app/providers/stt_deepgram.py`): `language=hi`, `interim_results`, `punctuate`, `numerals`,
`smart_format=false`, `endpointing=100`, `vad_events`, up to 50 `keyterm`s.

| Decision | Measured reason |
|---|---|
| `language=hi`, not `multi` | Streaming `multi` returned **nothing** for a lone "हां" (0/3 live clips), heard बीस as "This", Indore as "In there"; `hi` 6/6. Quantity accuracy on 150 Hinglish clips 76% → 85%, spurious "₹" 13 → 0. On 132 real code-switched lecture clips `multi` is marginally better (CER 22.8% vs 23.7%) → compensated by keyterms |
| `smart_format=false`, `numerals=true` | smart_format inserted "₹" into quantities; config study 51% → 71% quantity accuracy |
| keyterms = names on this call + product spec words + trade words (+ pitch vocabulary in trainer mode) | "Scheduled" became "सुबोध" in Hindi mode without boosting; boosting the generic word "Pipe" made "पीस" → "Pipe" 27/150 times, so generic product words are excluded |
| `endpointing=100` | We decide end-of-turn ourselves; lower value only makes Deepgram hand text over sooner (first text 0.6 → 0.4 s after speech) |
| auto-reconnect with time offset | Deepgram closes idle/blipped sockets silently |

### 4.4 Word cleaning (`_clean`, per transcript event)
- Drop words already committed (`end ≤ committed_until`): interim→final duplicates.
- **Confidence**: drop words < 0.4 … *except* loud words (≥ 0.5 × caller level, or ≥ 1500 uncalibrated) while the
  agent is silent. Deepgram scored a lone "हां" at 0.2–0.5 and the turn vanished.
- **Near-field gate** (only while the agent holds the floor): drop words whose energy < 0.33 × caller level (p75
  of the caller's own word energies; 5+ samples to calibrate). Blocks TV/people in the room from barging in.
- **Echo filter**: fuzzy match (≥ 80) against what the agent is currently saying; ignored for texts < 6 chars.
- Strip false currency ("₹500 piece" → "500 piece").

### 4.5 End of turn (`_tick` → `_commit_turn`)
Commit when **silence ≥ budget** (VAD) **or** transcript unchanged for budget + 900 ms (VAD keeps firing on fans/TV).

Budget = `silence_budget_ms(text, last_agent_line, human_is_pitching)`:

| Situation | Budget |
|---|---|
| Trained turn detector p(done) ≥ 0.85 | **200 ms** |
| p ≤ 0.10, or rule says incomplete ("aur…", "500" without unit) | 1100 ms |
| Practice calls (human is pitching in sentences) | 500 ms, never the 200 ms path |
| Otherwise | 400 ms |

**Turn detector** (`app/pipeline/turn_model.py`, trained in `training/turn/`): char + word n-grams of the caller's
words, the last two words, and the agent's last line (context) → logistic regression, ~1 ms on CPU. Trained on
synthetic utterances, simulated + real caller turns, 2,694 colloquial Hinglish customer turns, and contextual short
answers. Held-out: **91.4%** accuracy on the hardest set (rule: 47%); says "done" mid-sentence 8.9%.

Before committing: play an instant **acknowledgement filler** (§5.6), send `Finalize`, wait ≤ 600 ms for the final;
if the final re-scores everything below threshold, keep what was heard (the interim).

### 4.6 Missed-answer rescue
VAD heard a real burst (≥ 0.2 s, loud enough, ended over the end of agent audio) but STT gave nothing:
`Finalize` after 0.5 s → still nothing after 0.7 s → batch re-recognition of that clip (Deepgram prerecorded,
~2 s) → accept if confidence ≥ 0.8 and not an echo. Origin: a call sat silent 23 s after "हां".

### 4.7 Turn repair
- **Premature endpoint**: caller keeps talking after a commit → undo once, merge, keep listening.
- **Continuation**: words starting ≤ 0.8 s after the committed turn are the same sentence (one word suffices).
- **Backchannel vs answer**: "हां/जी/hmm" during agent speech is a backchannel and discarded — *unless* it
  lands in the last 1.5 s of a question, where it is the answer.
- **Caller hang-up** (agent modes): "call cut kijiye", "rakhiye/rakho", "bye" (Devanagari-safe matching, "ध्यान में
  रखिए" excluded) → one fixed goodbye and `[[END_CALL]]`, no LLM call.

---

## 5. Thinking: what the LLM sees and how its output is controlled

### 5.1 Two tracks per turn
```
caller turn ──► INSTANT TRACK (deterministic, < 5 ms) ──► private hints ──┐
            └─► BACKGROUND TRACK (state LLM, async) ──► slots JSON ───────┤ (used from the next turn)
                                                                          ▼
                    messages = history[:-1] + [system: hints] + [caller turn] ──► talker LLM (stream)
```
`call_state.build_messages` is the single function used by live calls, the gym and the training-data exporter, so
fine-tuned models are trained on exactly the format they serve.

### 5.2 Instant track (`app/agent/state.py::hints_for_turn`)
- **Catalogue match**: fuzzy search over names/aliases; Hindi-script trade words romanised first ("PVC पाइप" → "pvc
  pipe": 63 → 100 match score). Confusable products (PVC vs PPR) → "confirm which".
- **Quantity parser** (`app/agent/entities.py`): digits, Hindi 1–99 words, सौ/हज़ार/लाख/डेढ़/ढाई/साढ़े, units,
  NFC-normalised (the precomposed nukta "ज़" made 15000 parse as 15).
- **Conflict lock**: a confirmed quantity can only change through an explicit question (gym: 86.7% → 93.3% e2e).
- **Repeat = confirmation**: "बीस" when 20 m is known, or the same quantity with a unit → "treat as confirmed".
- **City match by consonant skeleton** (Indoor/इंदोर → Indore; "Dehai" no longer → Delhi): 3 false matches in
  1,761 caller lines (fuzzy ratio had 36).
- **Affirmatives** ("हां सही है") count as yes even at low ASR confidence.
- **Low ASR confidence** → ask once; **STUCK** (4 identical lead states) → offer WhatsApp/human.
- **Repeated question** (token-set similarity ≥ 55% with a recent caller turn) → "your last answer missed it".
- **Speaking-speed requests** → TTS pace ±0.15 (0.8–1.5) and a hint not to talk about it.
- Trainer mode: the persona's current interest/patience from the mood tracker.

### 5.3 Background track (state tracker)
Groq gpt-oss-120b → Sarvam fallback, JSON mode, no reasoning, one in flight at a time. Mode-specific schema
(buyer lead, seller notes, trainer mood: interest, patience, real need / hidden objection uncovered, plan pitched,
meeting asked, outcome). **Grounding**: a quantity is accepted only if the caller's own words contain it, or the
agent read it back as a question and the next caller turn was a clear yes (it once "repaired" garbled ढाई हज़ार into
1500). Outcomes set by the persona's own tags are never overwritten.

### 5.4 Talker LLM: `ChainLLM` (`app/providers/llm_openai.py`)
- Members tried in order. Per-member **circuit breaker**: 429 → 30 s, daily quota → 30 min, 402 (no credit) → 1 h.
- **Client rate limiter** (Sarvam 36 rpm) with priority: streaming voice turns go now and push background work back
  (practice call: first token 0.25 → 1.9 s when the mood tracker queued ahead of the voice).
- Fail-fast: 8 s to first token, 10 s silence mid-stream, 20–30 s per request, 120 s for long JSON.
- The first ~15 characters are buffered: an empty or truncated reply falls through to the next member before
  anything is spoken.
- Reasoning off on the voice path (thinking tokens = latency) and for the evaluator (reasoning on: 153 s timeout).

### 5.5 Output pipeline: token stream → speakable phrases
For every token:
1. `normalize_tags`: `ENDCALL`, `[END_CALL]`, "FOLLOW UP" → `[[END_CALL]]`… (a persona once *spoke* "ENDCALL").
2. Hold back a partial `[[` until the tag closes; strip tags (kept for after playback).
3. If an acknowledgement was already played, strip a duplicate leading "जी," (word-boundary regex).
4. Phrase splitting on `.!?।` (commas only for the first clause): Bulbul gets the first clause alone (≥ 8 chars,
   fast start) and the rest as **one** segment (≤ 160 chars) so intonation doesn't reset per sentence.
5. **Length cap**: stop after the sentence that crosses **110 characters** or 3 sentences, counted *before* grouping
   (grouped text once bypassed the cap: 27–41 s monologues). The LLM stream is cancelled; history keeps only what
   was spoken.
6. **Output guard** (`_guard`), before each phrase is spoken:
   - buyer mode: a *stated* quantity or city the caller never said is replaced by a re-ask (questions are allowed:
     "2,500 मीटर, सही है?" was correct when ASR garbled "ढाई हज़ार");
   - seller mode: any price other than the plan's, and any payment/activation/discount/custom-plan claim, is
     replaced by an approved line (live call invented "Custom Mini Plan ₹30,000" and "पेमेंट मिल गया").
7. Drop narration ("The user said…"), markdown; **spoken-Hindi normaliser** (क्षमा कीजिए → सॉरी, कृपया → प्लीज़,
   आवश्यकता → ज़रूरत) for Devanagari voices.

**Script per voice** (`voice_script`): Cartesia → Roman Hinglish; Bulbul → Devanagari with digits (11/16 vs 8/16
quantities understood in a round-trip test); Kokoro → Devanagari with Hindi number words.

### 5.6 Latency masking
Acknowledgement fillers ("जी," "हम्म," "अच्छा,"; neutral, never "समझ गई" before "समझ नहीं पाई") are synthesised
once per call in the call's voice and played at the endpoint (~0.4 s), only after substantive answers (≥ 3 real
words) and about half the time.

---

## 6. Barge-in: two stages

```
agent speaking ── caller's loud voice ≥ 300 ms ──► STAGE 1: send "pause" (client suspends playback) ~0.3–0.8 s
                    (p75 of last 10 frames ≥ 0.6 × caller level)
                         │
                         ├─ STT words from a burst that ended ≤ 1.5 s ago:
                         │     ≥ 2 real words, or 1 if the burst was loud (≥ 0.4 s, ≥ 0.6 × level)
                         │     → STAGE 2: "clear", cancel LLM + TTS, history keeps only heard words  (~1.3 s)
                         │
                         └─ no words within 1.3 s and caller quiet ≥ 0.6 s → "resume" (false alarm: cough, "hmm")
                              after 2 false pauses in one reply, soft-pause is off (speakerphone echo)
```
Why: STT words lag speech by 0.4–1.5 s; requiring the caller to still be talking when words arrived meant the agent
finished its sentence first (live call: 4 interruptions, 0 barge-ins). Backchannels never stop the agent. What the
caller heard is estimated from played duration (`spoken_text_until`) and is all the model remembers.

---

## 7. Speaking: TTS (`app/providers/tts_sarvam.py`, `tts_fallback.py`)

Bulbul v3 over WebSocket, one socket per reply (closing it cancels synthesis):
- config: `hi-IN`, speaker per persona (`"<speaker>:<fallback voice>"` ids: ratan, kabir, amit, pooja, kavya; neha for
  the agent), `pace` per call (default 1.2, caller-adjustable), `linear16` @ 24 kHz.
- **flush after every pushed segment** (without it Bulbul held "समझ गई।" until the next sentence: +1.5 s); the stream
  ends when every flush has been answered by a `final` event.
- **Raw PCM, not MP3**: per-fragment MP3 decoding added gaps every 0.36 s.
- Audio shaping: trim lead silence of each segment to 40 ms and tail to 140 ms (last chunk held back until `final`);
  cap internal pauses > 260 ms to 200 ms, also across chunk boundaries (was 360–510 ms).
- Measured: first audio ~0.5 s; full reply first audio 1.1–1.6 s voice-to-voice in live calls.

`FallbackTTS`: cloud voice first; on failure/402 → Kokoro (on-device). Cartesia provider retained (Roman Hinglish).

---

## 8. Mode logic (`app/agent/playbooks.py`)

**Trainer personas** (the product): 5 suppliers (busy Ramesh, price-sensitive Gurpreet, angry Sunil, confused Meena,
curious Neha), each with: distinct voice and opening line; public profile; personality; **hidden** situation, real
need and objection (revealed only to good questions); explicit *agrees-if* / *ends-if* rules; never agrees in the
first two exchanges; never proposes the meeting itself; sceptical of invented programmes/"100%"; ≤ 25 words per
reply; **style examples** from real colloquial Hinglish caller lines (phrase bank, banking words filtered).
Outcome tags `[[MEETING_BOOKED]]`, `[[FOLLOW_UP]]`, `[[END_CALL]]` end the call; a tag on a reply that asks a
question, or a hang-up without closing words, is ignored in code (`call_ending_tags`).

**Plan facts** live in one place (`BASIC_MONTHLY_PLAN`, `app/agent/knowledge.py`; stated assumptions) and feed the
UI brief, the seller-pitch agent, the evaluator and simulated trainees.

---

## 9. After the call (`app/server.py::post_call`, shielded from client disconnects)

```
save record (transcript, words, segments, metrics, events, slots, providers, source) + stereo WAV
   → PII redaction (phone, email, GSTIN, PAN, Aadhaar patterns) before storage; calling window 09:30–20:30
   → scorecard (app/analysis/scorecard.py)
        speech metrics from the timeline (exact): talk share, WPM, longest monologue, questions (incl. Hindi
        question words), interruptions, response gaps, latency p50/p95
        LLM judge (Sarvam-105b, temperature 0, reasoning off, ~6 s): mode rubric, TRAINEE/SUPPLIER-labelled
        transcript, plan facts, hidden persona info, measured speech numbers; evidence quote per criterion
        code: clamp 1–5, "not applicable" excluded, discovery capped at 2 if no questions, evidence must be the
        trainee's words (else one targeted re-score), overall = weighted mean (opening 10, discovery 20, pitch 20,
        objections 20, meeting ask 20, communication 10)
   → audit (buyer mode): second transcription of the caller channel (Deepgram batch with full context, or our
        Whisper offline) re-extracts quantities; lead flagged if unsupported (caught 20,000 vs 2,500 live)
   → WhatsApp follow-up draft from structured slots (template, not LLM)
```
Storage: `data/calls/<id>.json`, `.wav`, `.score.json`. Simulator calls are tagged `source=simulator`.

---

## 10. Console (`web/`, `app/console_api.py`)
Practice call (persona cards, brief + plan cheat-sheet, live mood + checklist, per-turn latency, scorecard and
reveal), Call library (recording, transcript, scorecard; test calls hidden by default), Analytics, Quality (trainer
validation: expert vs weak per persona; agent gym results), Control tower (provider health, fallback chains,
turn-taking parameters, compliance window). `/record` collects real-voice ASR test recordings.

---

## 11. Offline profile in detail
- **LLM server** (`app/local_llm_server.py`): OpenAI-compatible; one scheduler thread owns MLX and steps all active
  generations, voice (streaming) jobs before background jobs at **token level**; per-prefix KV cache (first token
  2.5 → 0.7 s); jobs cancelled when the HTTP client disconnects (abandoned generations once ground the machine to a
  halt under memory pressure).
- **STT**: Whisper-turbo + our LoRA merged into MLX weights, single thread; repeat-collapse post-filter.
- **TTS**: Kokoro-82M Hindi on CPU (8 threads; MPS was 3× slower on unseen text).
- Memory: ~6–8 GB for the stack; stop it while running cloud demos on a 16 GB laptop (swap thrash measured).

---

## 12. Measure → improve loop (why this is not a wrapper)

| Harness | What it does | Example finding |
|---|---|---|
| `gym/run.py` | Simulated buyers with ground truth + ASR noise channel calibrated on live errors; entity metrics + judge | Conflict lock: quantity 86.7 → 93.3% |
| `gym/trainer_sim.py` | Simulated **expert/weak** trainees vs production personas and evaluator | expert 6/10 meetings vs weak 0/10; caught personas ending calls mid-question, a pushover persona, a judge crediting unasked questions |
| `scripts/replay_call.py` | Replays a real call's mic audio through the live pipeline with a state timeline | found the dropped "हां", the multi-mode STT failure, split turns |
| `scripts/voice_sim.py` | Full-audio calls with a synthetic caller (`--barge`, `--noisy`) | barge-in reaction 0.33–0.84 s |
| `training/asr/eval_*.py` | STT on 150 synthetic + real-voice + 132 real code-switched clips | hi vs multi decision |

**Training** (Kaggle T4, Unsloth):
- SFT: Qwen3-4B, QLoRA r16/α32 on all 7 projection types, prompt-masked, on verified teacher dialogues (only
  dialogues that met ground truth and every rule). On-device lead qualification **40% → 70%**.
- DPO: second LoRA on the SFT model (reference = SFT), rule-based + judge-verified pairs, stacked adapters in MLX.
  v2 (171 pairs, lr 2e-5 × 4 epochs, no held-out eval) did not beat SFT (65% vs 70%); v3 recipe: more pairs, lower
  LR, 2 epochs, held-out eval watching `logps/chosen`.
- Whisper-turbo LoRA r32 on Hinglish quantity/product speech: real-voice quantity accuracy 12% (base) → 84–88%.
- Turn detector (above). Phrase bank from public colloquial Hinglish (style for personas).

---

## 13. Failure handling

| Failure | Handling |
|---|---|
| LLM 429 / quota / no credit / hang | Circuit breaker + next chain member; fail-fast timeouts; truncated reply never spoken |
| Sarvam TTS out of credit | FallbackTTS → Kokoro automatically |
| Deepgram socket closed | Reconnect with audio-clock offset |
| STT silent on a short answer | Finalize → batch rescue |
| Turn committed too early | Undo once + merge |
| Caller talks over agent | Two-stage barge-in; history = what was heard |
| Echo / background talk | Near-field gate, echo filter, false-pause cap |
| LLM invents values or claims | Grounding (state), output guard (speech), audit (post-call) |
| Monologue / no hang-up / loops | Length cap; hang-up intent; STUCK and repeated-question hints |
| Judge misattributes evidence | Code check + one targeted re-score |
| Batch jobs eat paid credit | Gym/sim/rescore default to Groq; paid only with `ALLOW_PAID_BATCH=1` |

---

## 14. Latency budget (cloud, measured on live calls)

```
caller stops ─► endpoint 200–600 ms ─► LLM first token 0.25–0.45 s ─► first clause ─► TTS first audio ~0.35 s
                (acknowledgement filler plays here, ~0.4 s)
voice-to-voice p50 ≈ 1.2–1.4 s (range 0.7–1.7 s);  barge-in: pause 0.3–0.8 s, stop 1.3 s
```
Levers already pulled: Hindi-mode STT + endpointing 100, trained turn detector, flush-per-segment TTS, raw PCM,
first-clause push, rate-limiter priority. Next: speculative LLM start on stable interims; co-located inference.

---

## 15. Security, privacy, compliance
API keys only in `.env` (gitignored); PII redacted before storage; calling-window policy in the control tower;
external datasets: CC BY 4.0 (audio, attributed), colloquial Hinglish text (licence not stated → prototype only,
derived phrase bank flagged); generated training data from real calls git-ignored.

---

## 16. Scaling to production
- **Stateless workers**: all call state lives in the `CallSession`; scale horizontally behind a load balancer with
  sticky WebSockets. Local compute per call is VAD + turn model (~1 ms per 32 ms frame), so ~10–20 calls per vCPU.
- **Telephony**: swap the browser socket for a SIP/PSTN media stream (Exotel/Twilio, 8 kHz μ-law resampled); the
  `on_audio` / `send_audio` interface is unchanged.
- **Ceilings are provider quotas**: per-role chains, client rate limiting and breakers spread load; at volume,
  provisioned throughput or a self-hosted talker (vLLM + LoRA) for ~100 ms first token.
- **Async post-call**: move scorecard/audit to a task queue; records to object storage; per-criterion trends per
  trainee for coaches.
- **Observability**: every turn already logs endpoint, TTFT, TTS TTFB, voice-to-voice, events; export to a metrics
  store with alerts on fallback rate, barge-in false-pause rate, empty-reply rate.

---


### 16a. Before real phone calls (checklist)
1. **Transport**: an Exotel Voicebot adapter behind `on_audio` / `send_audio` (16 kHz 16-bit PCM in; outbound
   chunks in multiples of 320 bytes, at least 3,200; interrupt with `clear`, track playback with `mark` events),
   with the same fallback/circuit-breaker pattern as `ChainLLM` across operators.
2. **Outbound etiquette**: hold `pb.opening` until the callee says hello or ~1.5 s of silence passes.
3. **Operator announcements** ("switched off / not reachable"): log the first ~8 s of the first ~200 test calls,
   build the match list from that real data, end those calls early.
4. **Audio**: Python 3.13 has no `audioop`; use `soxr` streaming resampling and numpy (or `audioop-lts`) for μ-law.
5. **Re-tune on narrowband audio**: the rescue loudness floor (`settings.tt.rescue_floor_rms`) and the
   loudness ratios; re-run `training/asr/eval_real.py` on phone clips; retrain the turn detector with phone
   transcripts before trusting its 200 ms fast path.
6. **Compliance**: enforce `within_calling_window()` in the dialer; key any per-buyer memory by
   `sha256(phone + salt)`; everything stored goes through `redact_record`.

## 17. Known limitations
No real IndiaMART recordings (personas and rubric not yet calibrated on real suppliers); evaluator needs agreement
study with senior trainers (±8 points run-to-run, model-dependent); persona outcomes vary between runs; ~1.2–1.4 s
replies vs ~0.5 s human; browser only; offline student not trained to play suppliers; no follow-up-call scenario;
personas' hidden details not randomised per call.
