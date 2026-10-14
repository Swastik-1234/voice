# System design

Vendors provide the commodity models: Deepgram STT, Sarvam LLM and Bulbul TTS. Everything that decides how a
call *feels*, and whether its data is *right*, is ours: turn-taking, barge-in, audio shaping, grounding,
evaluation and training. Every module below exists because a measured failure required it.

## 1. Live call path (cloud profile)

```
 Browser mic (16 kHz PCM, 32 ms frames, echo-cancelled)
    │  WebSocket /ws
    ▼
┌──────────────────────────── CallSession (app/pipeline/session.py) ───────────────────────────┐
│                                                                                             │
│  ┌─────────────┐   ┌──────────────────────┐   ┌─────────────────────────────────────────┐   │
│  │ Silero VAD  │   │ Deepgram nova-3      │   │ Word cleaner                            │   │
│  │ (ONNX, local│   │ streaming, multi,    │──▶│ • confidence filter, but keep LOUD low- │   │
│  │  32 ms)     │   │ numerals, keyterms   │   │   confidence words while agent silent   │   │
│  └─────┬───────┘   └──────────▲───────────┘   │ • near-field gate (caller's own level)  │   │
│        │                      │ Finalize      │ • echo filter (agent's current text)    │   │
│        ▼                      │               └──────────────────┬──────────────────────┘   │
│  ┌──────────────────────── Turn manager (40 ms tick) ───────────▼──────────────────────┐   │
│  │ end-of-turn = VAD silence OR transcript stable; budget 400 ms, 1100 ms after       │   │
│  │ "aur… / 500…" (incomplete).  Missed answer → Finalize → batch re-recognition.       │   │
│  │ Cut mid-sentence → undo + merge.  "हां" over the end of a question = an answer.     │   │
│  │ Barge-in needs STT-confirmed words (not VAD alone): no false stops from noise.      │   │
│  └──────────────┬─────────────────────────────────────────────────────────────────────┘   │
│                 ▼                                                                          │
│  ┌─────────── Instant track (deterministic, <5 ms) ──────────┐  ┌── Background track ───┐  │
│  │ catalogue match · quantity parser (Hindi number words) ·  │  │ state-tracker LLM     │  │
│  │ fuzzy city (Indoor→Indore) · CONFLICT lock on confirmed   │  │ (Groq) → slots JSON   │  │
│  │ quantity · repeat = confirmation · STUCK → WhatsApp       │  │ + GROUNDING check:    │  │
│  │ → private hints prepended to the caller's turn            │  │ number must appear in │  │
│  └─────────────────────────────┬─────────────────────────────┘  │ caller's own words    │  │
│                                ▼                                └───────────────────────┘  │
│  ┌───────────── Talker LLM (ChainLLM) ─────────────┐                                       │
│  │ Sarvam-105b → Groq qwen3 → gpt-oss (fallback),   │  circuit breakers, rate limiter,     │
│  │ streamed tokens                                  │  fail-fast timeouts                  │
│  └──────────────────────────┬──────────────────────┘                                       │
│                             ▼                                                              │
│  ┌──────── Speech shaping (ours) ────────┐   ┌──────── Bulbul v3 (Sarvam) ─────────┐       │
│  │ strip tags/markdown/narration,        │──▶│ linear16 PCM, flush per segment,    │       │
│  │ formal→spoken Hindi (क्षमा→सॉरी),      │   │ sentence 1 alone (fast start),      │       │
│  │ drop duplicated "जी," after filler    │   │ rest as ONE segment (prosody)       │       │
│  └───────────────────────────────────────┘   └──────────────┬──────────────────────┘       │
│                                                             ▼                              │
│                       trim lead/tail silence, cap pauses at 200 ms, instant filler (जी…)    │
└─────────────────────────────────────────────────────────────┬──────────────────────────────┘
                                                              ▼  PCM 24 kHz → browser
```

## 2. After the call
Stereo recording → PII redaction → **second-model audit** (Deepgram batch with full context, or our fine-tuned
Whisper on-device) re-checks the quantity → **scorecard** (LLM judge with timestamped evidence + speech
metrics) → WhatsApp follow-up draft → lead CSV. A lead whose quantity the audit can't find is flagged before
it reaches sellers.

## 3. Measure → improve loop (why this isn't a wrapper)
```
 gym (simulated buyers with ground truth + ASR noise channel calibrated on real errors)
   → metrics (entity accuracy, qualification, judge)        ← every change is A/B tested here
   → verified dialogues → SFT data;  student failures → DPO pairs (rule-based, judge-free)
   → Kaggle T4: QLoRA SFT → DPO (ref = SFT) on Qwen3-4B;  Whisper-turbo LoRA on Hinglish numbers
   → MLX conversion → on-device profile (no internet: MLX LLM + MLX Whisper + Kokoro)
 replay_call.py: real call mic audio → same pipeline → state timeline (finds turn-taking bugs)
```

## 4. What is custom vs vendor

| Layer | Vendor-only wrapper | This system |
|---|---|---|
| End of turn | vendor VAD / fixed silence | Silero + transcript stability + Hinglish-aware budget + rescue of missed answers + undo/merge |
| Barge-in | any sound stops the bot | STT-confirmed words, near-field gate, echo filter, backchannel vs answer |
| Entities | whatever the LLM writes | deterministic parser, fuzzy city, conflict lock, grounding check, post-call audit |
| Voice | raw TTS stream | segmenting for speed + prosody, pause shaping, spoken-Hindi normaliser, instant fillers |
| Reliability | one provider | fallback chains, circuit breakers, rate limiting, boot probe, Kokoro TTS fallback |
| Quality | manual listening | gym + judge + replay harness; regression numbers per change |
| Models | none | SFT + DPO student (offline), fine-tuned Whisper (84-88% vs 12% base on real voice) |

## 5. Scaling to production
* **Stateless workers:** one CallSession per WebSocket; all state is in the session and is written to storage
  at the end. Scale horizontally behind a load balancer with sticky WebSockets; ~1 vCPU handles ~10-20
  concurrent calls (VAD is the only local compute, ~1 ms per 32 ms frame).
* **Telephony:** replace the browser socket with a SIP/PSTN media stream (Exotel/Twilio, 8 kHz μ-law →
  resample). The session API (`on_audio`, `send_audio`) is unchanged.
* **Provider limits are the real ceiling:** the per-role ChainLLM, client rate limiter and circuit breakers
  spread load and fail over. At volume: provisioned throughput or a self-hosted talker (below).
* **Storage/queue:** call records → object store; post-call audit/scorecard → task queue (now an in-process
  shielded task).
* **Self-hosted talker (next):** serve a fine-tuned model with vLLM + LoRA on one GPU for ~100 ms first token
  and full control. Today our 4B student qualifies 70% vs Sarvam's 83%, so the talker stays Sarvam. Our
  fine-tunes are used where they win: offline mode and post-call Whisper.
