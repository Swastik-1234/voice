# Asha: a Hinglish voice sales agent, built from scratch and trained in a simulation gym

A real-time voice agent for IndiaMART-style sales calls, plus the infrastructure to **measure and improve it**:
a simulation gym with ground-truth buyers, an ASR error model calibrated on live failures, and an SFT → DPO
pipeline that distils the production agent into a small model that runs fully offline on a laptop.

The design follows how IndiaMART runs its own voice bot (IM VANI, ~1 lakh calls/day), and targets the three
failure modes IndiaMART names publicly: **misheard quantities, similar-sounding product terms, and names**.
See [docs/RESEARCH.md](docs/RESEARCH.md).

## What it does

| Mode | AI role | Human role | Output |
|---|---|---|---|
| 📦 **Buyer qualification** (VANI-style) | IndiaMART caller | Buyer | Structured lead: product, specs, quantity+unit, city, timeline, purpose. Read-back confirmation, WhatsApp/human handoff |
| 💼 **Seller pitch** | IndiaMART sales consultant | SME seller | Package recommendation, objection handling, next step |
| 🎯 **Sales training** | SME seller with a *hidden* budget, objection and need | Sales trainee | Coaching scorecard with timestamped evidence plus a "what they were hiding" reveal |

**Operator console** (http://localhost:8765):

| Page | What it shows |
|---|---|
| Live call | Talk to the agent; live lead capture, per-turn latency, events; post-call QA scorecard, audit and WhatsApp follow-up draft |
| Call library | Every call with its recording, PII-redacted transcript, QA score, audit verdict, and CSV export of leads |
| Analytics | Calls, qualification rate, QA score, audit-verified rate, median latency, handoffs |
| Agent quality | The agent's measured performance on simulated buyers, broken down by buyer behaviour |
| Control tower | Provider health at boot, fallback chains, turn-taking parameters, compliance policy |

**After every call:** a QA scorecard (LLM judge, evidence required), speech analytics, a **second-model audit**
that re-transcribes the recording and re-checks the captured quantity (IndiaMART runs the same check before
matchmaking), and a WhatsApp follow-up drafted from the structured lead. **PII** (phone, email, PAN, GSTIN,
Aadhaar) is redacted before anything is written to disk.

## Architecture

```
Browser mic (WebRTC echo cancellation) ──16 kHz PCM──► FastAPI WebSocket ──► CallSession (orchestrator)
                                                                     │
      ┌──────────────────────────────────────────────────────────────┼──────────────────────────────┐
      │ Silero VAD (32 ms frames) ─► near-field gate ─► barge-in     │ Streaming STT (Deepgram       │
      │ endpointing = VAD silence OR transcript stable, budget        │  nova-3 multi / local         │
      │ depends on WHAT was said ("aur…", "500…" → wait longer)       │  MLX-Whisper) + reconnect     │
      └──────────────────────────────────────────────────────────────┼──────────────────────────────┘
                                                                     ▼
   per-turn hints (local, ~1 ms): catalogue match · quantity parser · confusable warning · CONFLICT lock
                                                                     ▼
   Talker LLM chain (Sarvam 105B-conversations → Groq fallback | local MLX student) ─ streamed by phrase ─►
   TTS (Sarvam Bulbul | Cartesia | local Kokoro) ─► browser          ║  background: state tracker LLM → lead JSON
                                                                     ▼
   Post-call: recording (stereo) · speech analytics · LLM-judge scorecard with evidence
```

Every vendor sits behind an interface ([app/providers](app/providers)). Each LLM *role* (talker, state,
judge, gym caller) is a **fallback chain** with a circuit breaker, per-provider rate pacing and fail-fast
timeouts. `PROFILE=offline` runs everything on-device.

## Decisions backed by measurements

| Decision | Evidence |
|---|---|
| **Talker = Sarvam `105b-conversations`** | [scripts/bench_llm.py](scripts/bench_llm.py): first token 205-440 ms, correct Hindi gender agreement, natural confirmations. Groq qwen-27B: 340-510 ms; its free tier (8k tokens/min, 200k/day) went silent mid-call |
| **Deepgram: `numerals` + no "Pipe" keyterm boost** | [training/asr/eval_deepgram.py](training/asr/eval_deepgram.py) on 150 held-out clips: boosting "PVC Pipe" made "पीस" → "Pipe" 27×; quantity accuracy 51% → **70.6%** after the fix |
| **Two-track LLM design** | Hints are local and instant; slot extraction runs in the background off the voice path |
| **Confirmed-entity lock** | Gym found that a confirmed 150 → misheard 450 was silently accepted; after the fix quantity accuracy went 86.7% → **93.3%** |
| **Near-field word gating** | Background talkers were interrupting the agent. Gating words by their audio energy relative to the caller's own level (learned at p75) dropped 6-7 background words per call in the noisy-room simulation |
| **Hint inside the user turn for local models** | Keeps the system prefix stable, so the MLX KV prefix cache reuses ~85% of the prompt: first token 2.5 s → **0.7 s** on an M4 |

## The simulation gym ([gym/](gym))

* **Ground-truth buyers** ([gym/scenarios.py](gym/scenarios.py)): product, specs, quantity, city, timeline, plus traits
  that trigger the known failure modes: Hindi number words, no unit, confusable products, product pivots,
  vague briefs, busy or angry callers, self-corrections.
* **ASR noise channel** ([gym/asr_noise.py](gym/asr_noise.py)) calibrated on errors observed live. In three live
  calls Deepgram turned *"dhai hazaar"* into 3,000, 20,000 and 5,000.
* The agent side runs the **exact production code path** (same prompt, hints, state tracker, message builder).

| Same 30 scenarios (seed 101) | Groq qwen | Sarvam | Sarvam + conflict lock |
|---|---|---|---|
| Full qualification | 31.6% | 80.0% | **83.3%** |
| Quantity accuracy | 47.4% | 86.7% | **93.3%** |
| Calls with Hindi number words, qualified | – | 60% | **80%** |
| Calls where the buyer corrected the agent, qualified | – | 60% | **90%** |
| Judge mean (0-100) | 73.1 | 83.7 | **90.4** |

## Training ([training/](training))

1. **SFT data by rejection sampling:** keep only dialogues that *succeeded against ground truth* and scored
   ≥ 80 by the judge, and only turns that pass every deterministic rule ([training/rules.py](training/rules.py)).
2. **SFT:** Qwen3-4B-Instruct, QLoRA via Unsloth on a Kaggle T4, loss on assistant turns only.
3. **DPO (on-policy):** the SFT model samples 4 replies per hard prompt; rules and a comparative judge
   ranking build chosen/rejected pairs. **The reference model is the SFT model**, not the base.
4. **ASR:** Whisper large-v3-turbo + LoRA on synthetic Hinglish B2B speech (Kokoro + MMS voices, with
   telephone, noise and speed augmentation). Evaluated on **different TTS voices** (Cartesia) so gains can't
   come from memorising one engine. Scored on entity accuracy, not just WER.
5. Everything is orchestrated from the laptop: [training/kaggle_jobs.py](training/kaggle_jobs.py) uploads data,
   launches GPU jobs, polls them and downloads outputs.

Results, including a failed SFT run and how it was caught: [docs/RESULTS.md](docs/RESULTS.md).

## On-device mode (no cloud)
`PROFILE=offline` runs the whole agent on an Apple-Silicon laptop:
* **STT:** our fine-tuned Whisper-turbo (LoRA baked into MLX weights). Real-voice quantity accuracy **88%** vs 12% for the base model.
* **LLM:** Qwen3-4B 4-bit on MLX + our SFT adapter (end-to-end lead qualification **40% → 70%** vs the base model; DPO adapters available) (PEFT LoRA converted to MLX, stacked exactly).
  A custom OpenAI-compatible server with a single MLX thread, **token-level priority for voice turns**, and per-prefix KV caching.
* **TTS:** Kokoro-82M Hindi in its own process (PyTorch and MLX crash when they share one process on macOS).

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && ./scripts/download_models.sh
cp .env.example .env    # DEEPGRAM_API_KEY, CARTESIA_API_KEY, SARVAM_API_KEY, GROQ_API_KEY
.venv/bin/uvicorn app.server:app --port 8765        # open http://localhost:8765 (Chrome, headphones)
```
Or start everything (cloud :8765, on-device :8766, local LLM :8081, local TTS :8082): `scripts/start_all.sh`

Offline (Apple Silicon, no API keys):
```bash
.venv/bin/python -m app.local_llm_server --port 8081 &
PROFILE=offline .venv/bin/uvicorn app.server:app --port 8765
```

Gym and tools:
```bash
.venv/bin/python -m gym.run --n 30 --seed 101 --judge                 # evaluate the agent
.venv/bin/python scripts/voice_sim.py buyer_qualification "PVC Pipe" --noisy   # full-audio call test
.venv/bin/python scripts/rescore.py <call_id>                         # re-run a call's scorecard
```

## Honest limitations
* The gym's buyers and ASR noise are synthetic. They are calibrated on real failures but are not real
  customers. The next step is to replay real call recordings through the post-call audit.
* Package prices in the knowledge base are illustrative, not IndiaMART's.
* Phone telephony (Exotel/Twilio, 8 kHz μ-law) is not wired up. The transport is isolated, so it would be a new adapter.
