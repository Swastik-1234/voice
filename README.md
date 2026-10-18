# AI role-play trainer for sales executives (voice, Hinglish)

A new sales executive phones an AI that plays a **supplier** (busy, angry, price-sensitive, confused or curious),
pitches a basic monthly subscription plan, and tries to get a **meeting**. When the call ends they get a **score out of
100 with evidence-backed feedback**: their own words quoted at each moment, what to say instead, what the supplier
was hiding, and whether they uncovered it.

Built for the IndiaMART "AI Role-Play Trainer for Sales Executives" brief. Submission documents:
[docs/SUBMISSION.md](docs/SUBMISSION.md) (platform, metrics, assumptions, results) and
[docs/PROMPTS.md](docs/PROMPTS.md) (every prompt in full, with change notes).

The same voice engine also runs two **AI-agent demos** (the AI as the caller), which is where the speech stack, the
simulation gym and the fine-tuning work started. See [docs/RESEARCH.md](docs/RESEARCH.md).

## What it does

| Mode | AI role | Human role | Output |
|---|---|---|---|
| 🎯 **Practice call** (the product) | One of 5 suppliers, each with its own voice, a *hidden* situation, need and objection, and explicit "agrees to a meeting if / hangs up if" rules | Sales trainee | Weighted scorecard (opening 10, discovery 20, plan pitch 20, objections 20, meeting ask 20, communication 10) with timestamped evidence, "say this instead", practise-next, and a reveal of what the supplier was hiding |
| 📦 AI agent: buyer call | IndiaMART caller qualifying an enquiry | Buyer | Structured lead with read-back confirmation and WhatsApp/human handoff |
| 💼 AI agent: seller pitch | IndiaMART sales consultant | Seller | A model pitch to listen to |

**How the trainer is validated:** `python -m gym.trainer_sim --reps 2` runs simulated **expert** and **weak** trainees
against every persona with the production prompts and evaluator. Latest: expert 6/10 meetings, mean 58; weak 0/10,
mean 18 (shown on the Quality page).

**Console** (http://localhost:8765):

| Page | What it shows |
|---|---|
| Practice call | Pick a supplier and call; brief + plan cheat-sheet, live supplier mood and checklist, per-turn latency; scorecard after the call |
| Call library | Every call with its recording, PII-redacted transcript and scorecard |
| Analytics | Calls, scores, latency |
| Quality | Trainer validation (expert vs weak per persona) and the AI agent's measured performance |
| Control tower | Provider health, fallback chains, turn-taking parameters, compliance policy |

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
.venv/bin/python -m gym.trainer_sim --reps 2                          # validate personas + evaluator (expert vs weak)
.venv/bin/python scripts/voice_sim.py trainer sunil_angry             # full-audio practice call with a synthetic trainee
.venv/bin/python scripts/export_prompts.py                            # regenerate docs/PROMPTS.md from the code
.venv/bin/python -m gym.run --n 30 --seed 101 --judge                 # evaluate the agent
.venv/bin/python scripts/voice_sim.py buyer_qualification "PVC Pipe" --noisy   # full-audio call test
.venv/bin/python scripts/rescore.py <call_id>                         # re-run a call's scorecard
```

## Privacy and secrets

* **Keys** live only in `.env` (gitignored); `.env.example` lists every variable. On a host, set them as secrets.
* **Call recordings, transcripts and voice uploads are never in git** (`data/calls/`, `*.wav`, logs are ignored).
  They stay on the machine that ran the call. The call library shows them locally; on a public host set
  `CALL_LIBRARY=off` (the Docker default) and those routes return 404. The trainee still gets their own
  scorecard at the end of their call.
* **`ACCESS_CODE`**: when set, the console, the APIs and the call socket all need the code (entered once, kept in an
  httpOnly cookie). Without it, anyone who finds the URL can spend your Sarvam/Deepgram credit.
* PII (phone, email, PAN, GSTIN, Aadhaar) is redacted before transcripts are written to disk.

## Deploy

The `Dockerfile` runs the cloud voice path (no GPU needed; models in the image: Silero VAD + the turn detector,
5 MB). Fine-tuned adapters and the Whisper model are only for on-device mode and are not in the repo.

**Hugging Face Spaces (free, no card):** New Space → SDK *Docker* → push this repo to the Space (or link GitHub)
→ *Settings → Variables and secrets*: `SARVAM_API_KEY`, `DEEPGRAM_API_KEY`, `GROQ_API_KEY`, `ACCESS_CODE`.
Free CPU hardware sleeps after ~48 h without visitors and wakes on the next visit (~1 min).

```bash
docker build -t asha-trainer . && docker run -p 7860:7860 --env-file .env -e ACCESS_CODE=change-me asha-trainer
```

## Honest limitations
* No real call recordings were provided, so the personas come from the brief and common B2B objections; see
  docs/SUBMISSION.md §5. The evaluator needs calibrating against senior trainers before its scores carry weight.
* On-device mode was built and measured for the AI-agent demo; the on-device 4B model was not trained to play a
  supplier, so practice calls should use the cloud profile.
* Batch jobs (gym, simulations) use Groq and never spend paid Sarvam credit unless `ALLOW_PAID_BATCH=1`.
* The gym's buyers and ASR noise are synthetic. They are calibrated on real failures but are not real
  customers. The next step is to replay real call recordings through the post-call audit.
* Package prices in the knowledge base are illustrative, not IndiaMART's.
* Phone telephony (Exotel/Twilio, 8 kHz μ-law) is not wired up. The transport is isolated, so it would be a new adapter.
