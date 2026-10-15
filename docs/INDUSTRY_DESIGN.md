# How production sales voice agents are built (reverse-engineered) and what Asha should take from them

_Compiled 2026-10-15 from public sources only. No vendor publishes its full architecture, so every claim below
is tagged:_ **[stated]** _= the company says it publicly;_ **[inferred]** _= our reconstruction from what they
say and what has to be true for it to work. Vendor metrics are self-reported._

---

## 1. Who runs what (the model inventory)

| System | ASR | Dialogue / reasoning | TTS | Turn-taking | Source |
|---|---|---|---|---|---|
| **IndiaMART IM VANI** (built on SquadStack) | SquadStack **Arth** (in-house) | SquadStack in-house dialogue model + decision engine | not disclosed | not disclosed | IndiaMART blog, SquadStack |
| **SquadStack.ai** (platform) | **Arth / Arth V2**: trained on 600M+ min of real 8 kHz, full-duplex, **outcome-labelled** Indian sales calls; semantic WER 11.9% vs Deepgram nova-3 12.6%, Saaras v3 13.6% **[stated]** | LLM layer for intent + response, "decision engine" tied to lead scoring **[stated]**. Third-party coverage calls it "Maya", trained on 400M+ interactions and their outcomes (not on SquadStack's own pages) | in-house; MOS 4.23-4.85; "Goonj" 1,000+ voice profiles **[stated]** | barge-in stops TTS immediately **[stated]** | squadstack.ai |
| **Sarvam Samvaad** | Saaras v4 (native / romanised / code-mixed output) | open-weight models + **sarvam-105b-conversations** (dialogue-tuned), routed by request type; "a smaller model with a tight harness beats a bigger one" **[stated]** | Bulbul v3/v4 | VAD + tuned delay recommended for Indic | docs.sarvam.ai |
| **Decagon Voice 3** | in the duplex model | **two layers in parallel**: a fast conversational model listens/speaks; a stronger model does reasoning, tools and guardrails behind it **[stated]** + a **supervisor model** that watches live calls for safety **[stated]** | **Chord**: post-trained on real CX calls, changes pace per phrase (slows for numbers/codes) **[stated]** | duplex: talks through "mhm", yields on a real interruption | decagon.ai |
| **Sierra** | – | agents governed by **supervisory LMs** **[stated]**; evaluated with **τ-bench / τ²-bench** (an LLM plays the user, scored on the final state) | – | τ²-bench has full-duplex voice mode | sierra.ai, GitHub |
| **Retell AI** | – | – | – | proprietary turn-taking model, separate from LLM, fuses **prosody + semantic completion + adaptive pacing**, ~600 ms **[stated]** | retellai.com |
| **LiveKit turn detector** (open) | – | – | – | Qwen2.5-0.5B **distilled from a fine-tuned Qwen2.5-7B teacher**, ONNX INT8, ~25 ms CPU, **Hindi TPR 99.4% / TNR 96.3%**; v1 fuses audio + text **[stated]** | HF model card |
| **Pipecat Smart Turn v3** (open) | – | – | – | Whisper-tiny encoder + linear head, 8M params, **audio-only**, 12 ms CPU, 23 languages, open weights + data **[stated]** | HF, daily.co |
| **Gnani.ai Inya** | own | vertical **SLMs** for core flows, big LLMs only for open-ended turns; speech-to-speech models **[stated]** | own | – | gnani.ai |
| **Hyperbound / Second Nature** (sales *training*) | – | AI buyer personas generated from an ICP description or an uploaded deck; Hyperbound claims personas built from 2M+ h of real B2B calls **[stated]** | – | – | vendor sites |

**The pattern:** Indian sales-call vendors make their own **ASR on 8 kHz telephone audio** (the hardest part,
and where public data doesn't exist), use a **dialogue-tuned model inside a tight harness**, and rely on
**outcome labels from millions of real calls** as their moat. Western vendors put their effort into
**turn-taking** and **a parallel reasoner/supervisor** next to a fast talker.

---

## 2. Reconstructed IM VANI / SquadStack architecture

```
                    ┌────────────── PRE-CALL ──────────────┐
 Buyer enquiry ───► │ lead scoring / prioritisation [S]    │  DND scrub, 09:30-20:30 hard block,
 (search, viewed    │ context pack: products viewed,       │  140-series numbers [S]
  products, images) │ images, specs, city, qty, history [S]│
                    └───────────────┬──────────────────────┘
                                    ▼  dialer + telephony (8 kHz) [S]; auto-redial if dropped <10 s [S]
 ┌──────────────────────────────── LIVE CALL ────────────────────────────────────────────┐
 │ Arth ASR (8 kHz, code-switched, trained on own calls) [S]                              │
 │        ▼                                                                               │
 │ Dialogue layer: consent gate [S] → intent detection [S] → slot filling                 │
 │   • category knowledge for ~1 lakh B2B categories [S]                                  │
 │   • product pivot → IndiaMART Search API → new qualifying questions [S]                │
 │   • advisory: explains variants (e.g. capacitor types for a cement plant) [S]          │
 │   • guardrails restrict response scope (anti-hallucination) [S]                        │
 │        ▼                                                                               │
 │ Decision engine: confidence score per call/slot [S]                                    │
 │   ≥ threshold → continue │ < threshold → WhatsApp follow-up or human (full context) [S]│
 │        ▼                                                                               │
 │ TTS (in-house voices, MOS 4.2-4.85) [S]; barge-in stops TTS immediately [S]            │
 └───────────────────────────────────────┬───────────────────────────────────────────────┘
                                         ▼
 ┌──────────────────────────────── POST-CALL ────────────────────────────────────────────┐
 │ SECOND model re-transcribes + re-extracts specs/quantity → diff vs live capture →      │
 │ fix discrepancies BEFORE matchmaking [S]                                               │
 │ Eval system: Outcome · Sentiment · Execution per call, AI + human QA [S]               │
 │ A/B testing engine [S]; every call feeds training, QA scoring and voice [S]            │
 │ humans: audit, empathy-heavy calls, "train the AI on edge cases" [S]                   │
 └───────────────────────────────────────┬───────────────────────────────────────────────┘
                                         ▼
 ┌──────────────────────────────── LEARNING LOOP [inferred] ─────────────────────────────┐
 │ outcome labels (lead accepted by seller? order? callback?) join every transcript       │
 │ → ASR: fine-tune on hard audio where audit ≠ live capture                              │
 │ → dialogue model: imitate turns from calls that CONVERTED; prefer them over failed ones│
 │ → per-campaign prompt/policy variants A/B tested on live traffic, winners promoted     │
 │ phased rollout: low-variable use cases first, widen scope as metrics hold [S]          │
 └────────────────────────────────────────────────────────────────────────────────────────┘
 [S] = stated publicly
```

### Why it works (the parts that matter)
1. **The ASR is the moat, not the LLM.** All three failure modes IndiaMART names (quantities, names,
   similar-sounding products) are ASR/entity problems. SquadStack trained its own model on 8 kHz call audio
   and measures **semantic WER** (does the meaning survive?), not raw WER.
2. **Outcome labels close the loop.** "Outcome-labelled" audio means each call is tagged with what happened
   afterwards. That turns ordinary logs into a reward signal for RL-style training without a judge.
3. **Confidence-gated autonomy.** The bot never proceeds on an assumption; it drops to WhatsApp or a human.
   This is how they get to ~95% outcome accuracy while automating ~95% of calls.
4. **Two models check each other.** The live model captures the lead; a separate model with more context
   audits the capture before the lead gets used.
5. **Phased scope.** They started with low-variable flows and widened the agent's job only as metrics held.

---

## 3. Patterns from the other vendors worth copying

| Pattern | Who | How it works |
|---|---|---|
| **Fast talker + parallel reasoner** | Decagon Voice 3, Gnani (SLM + LLM), Sarvam ("small model + tight harness") | The talker only has to sound right *now*. Tools, search, policy checks and planning run in parallel and push results into the talker's context. During a slow lookup the talker narrates ("ek second, check kar rahi hoon") instead of going silent. |
| **Supervisor / guard model** | Decagon, Sierra | A separate model or rule set reads every outgoing reply (and the live transcript) and can block, rewrite or escalate. It works independently of the talker's prompt, so a jailbreak or drift in the talker doesn't disable it. |
| **Learned end-of-turn** | Retell, LiveKit, Pipecat | **Silence alone is the wrong signal.** Combine an *acoustic* model (Smart Turn: intonation, trailing-off) with a *semantic* one (LiveKit: "is this sentence finished?"), commit the turn when P(end) > threshold, and use silence only as a timeout. |
| **Per-phrase prosody** | Decagon Chord | Slow down for numbers, quantities and confirmations; speak small talk at normal pace. |
| **Simulated-user benchmark** | Sierra τ-bench | An LLM user with a hidden goal; success = the **final database state** matches the goal (not "the judge liked it"); reported as pass^k (the same task succeeds k times in a row) to measure reliability. |
| **Persona-based sales training** | Hyperbound, Second Nature | Personas generated from an ICP or a deck; scorecards on **talk ratio, methodology adherence (e.g. MEDDIC/SPIN), key moments**; mined from real calls for realism. |

---

## 3b. What REA (Reverse Engineer Anything) could and couldn't see

[REA](https://github.com/morluto/rea) v6.5.0 was run as a CLI (not installed into any agent config), in
**passive** mode: `list-browser-targets`, `inspect-web-page`, `analyze-web-bundle` against a throwaway Chrome
profile on a loopback debug port, on the public pages of SquadStack, Sarvam, Retell and Gnani (2026-10-15).

**Hard limit:** the models (Arth, the dialogue LLM, the TTS) run on the vendors' servers. REA reads binaries,
apps and web pages on *your* machine; it can't pull weights or prompts out of a remote API, and trying to get
past their authentication would be unauthorized access. What a client-side tool *can* show is which parts of
the stack are bought vs. built, and how the browser demos stream audio.

| Target | What the capture showed |
|---|---|
| squadstack.ai (home + voice-agent page) | Webflow site + HubSpot + GTM; no voice SDK in the page. Integration copy: **telephony via Exotel, Knowlarity, Ozonetel and Gupshup, with "multi-operator routing, redundancy and failover"**; CRM: Salesforce/Zoho/HubSpot/Meritto; data out to BigQuery/Redshift/S3. Banner links the Arth V2 benchmark post. |
| Squadstack/asr-demo-public (HF Space) | A three-line Gradio wrapper that `gr.load`s a **private** Space (`Squadstack/ASR-demo`). Nothing about the model is public. |
| gnani.ai | A live STT demo in the page: `getUserMedia({echoCancellation, noiseSuppression, autoGainControl})` → `ScriptProcessor(4096)` at **16 kHz** → raw PCM over a **WebSocket** with `?language_code=` (default `en-IN`). This is the same transport Asha uses. |
| retellai.com | Webflow marketing site; mentions Twilio and competitors (Vapi, Bland). No call SDK on the landing page. |
| sarvam.ai | Astro site + PostHog/Mixpanel + Cloudflare challenge; product assets on `assets.sarvam.ai` / `indus.sarvam.ai`. No call SDK on the landing page. |

**Arth V2 details SquadStack published** (from the benchmark post the banner links to):
- Trained from scratch on ~600M minutes from ~10 crore speakers covering 85% of pincodes; architecture and
  size not disclosed.
- **Semantic WER** = only errors that would change what the agent does next (a wrong EMI amount counts, an
  extra filler word doesn't). Reported 8.85% overall, 9.7% on heavy Hinglish, and only +3.8 points from clean
  to noisy (Nova-3 +5.8, Sarvam +8.0).
- **Error taxonomy:** wrong number (e.g. छब्बीस → छत्तीस), **flipped negation**, content errors.
- **Latency as finalize-to-response (FTR):** end of customer turn → final transcript, 67 ms on 80% of turns.
- **Benchmark design:** 863 real calls from 19 campaigns, a **3×3 grid of noise level × code-mixing level**,
  no vertical over 23% of the speech, checked for overlap with the training audio.

So SquadStack builds its own ASR and evaluation, and **buys telephony** (with failover across 4 Indian
operators). Gnani's public STT demo uses the same 16 kHz PCM-over-WebSocket transport Asha already has.

---

## 4. Asha vs. industry: gap analysis

What Asha **already matches** (often more rigorously than the public descriptions):

| Industry component | Asha equivalent |
|---|---|
| Post-call second-model audit | [app/analysis/audit.py](../app/analysis/audit.py) |
| Confidence → WhatsApp / human handoff | `understanding_confidence`, low-ASR streak → `[[WHATSAPP]]`/`[[HANDOFF]]` ([app/agent/state.py](../app/agent/state.py)) |
| Fast talker + background reasoner (light version) | instant hints track + background state-tracker LLM |
| Simulated users (τ-bench style) | [gym/](../gym): ground-truth buyers, ASR noise channel, final-state scoring |
| Per-call QA (AI judge with evidence) | [app/analysis/scorecard.py](../app/analysis/scorecard.py) |
| Compliance window, PII | [app/analysis/compliance.py](../app/analysis/compliance.py) |
| Sales-training personas with hidden state | trainer mode ([app/agent/playbooks.py](../app/agent/playbooks.py)) |

What's **missing**, in priority order:

### P1. Learned end-of-turn detection (Retell / LiveKit / Pipecat pattern)
*Today:* [app/pipeline/turn.py](../app/pipeline/turn.py) uses a word list ("aur", "toh", a trailing number) plus
fixed budgets of 400 ms and 1100 ms.
*Do:* run **Smart Turn v3** (audio, 12 ms, 23 languages; check the model card for Hindi before relying on it) and the **LiveKit multilingual
detector** (text, Hindi TNR 96%) on each VAD pause and fuse their scores:
```
p_end = w_a * smart_turn(audio_last_8s) + w_t * livekit_eou(transcript) ;  rule overrides: trailing number w/o unit → hold
commit if p_end > θ  (θ lower once silence > 300 ms; hard timeout 1500 ms)
```
*Measure:* use `scripts/replay_call.py` on the recorded calls in `data/calls`, and track **false cuts per
call** and **median stop-to-speak latency** before and after. Both models are small ONNX files that run on CPU
next to Silero, so they fit the current session loop.

### P2. Outcome labels and an outcome-weighted training loop (the SquadStack moat)
*Today:* training data is chosen by gym ground truth plus judge score ≥ 80.
*Do:* add an `outcome` block to each call record, filled in after the call:
`{lead_accepted_by_seller, seller_contacted, order_placed, buyer_complaint, callback_kept}` (in the demo these
can be simulated; in production they come from the CRM). Then:
- **SFT selection:** weight dialogues by outcome rather than judge score alone.
- **DPO pairs:** pair turns from the *same scenario state* where one call converted and the other didn't
  (this needs no judge, and the judge quota was the DPO v2 bottleneck in [RESULTS.md](RESULTS.md)).
- **Judge calibration:** check that the judge score predicts the outcome; if it doesn't, the rubric is wrong.

### P3. Calibrated confidence → handoff (VANI's "never proceed on assumptions")
*Today:* `understanding_confidence` is whatever number the state-tracker LLM reports, which is not calibrated.
*Do:* build features per lead (ASR word confidence of the quantity span, whether the read-back was confirmed,
CONFLICT events, grounding result, live-vs-audit agreement) and fit a **logistic regression on gym runs**
with the label "lead was correct". Pick the threshold for a target precision (e.g. 95% of auto-accepted leads
are correct), and send everything below it to WhatsApp or a human. Report a **coverage vs. accuracy curve**,
which is the same trade-off IndiaMART describes (95% automated, 95% accurate).

### P4a. Copy Arth V2's evaluation method (found via the REA pass)
- **Semantic error taxonomy**, not just quantity/product/city accuracy: add `wrong_number`, **`flipped_negation`**
  ("nahi chahiye" heard as "chahiye", "haan" vs "nahi" on a read-back) and `content_error` buckets to
  `training/asr/eval_*.py`. A flipped negation on a read-back confirms the wrong quantity, which no current
  Asha metric catches.
- **3×3 grid:** report every ASR number across noise (clean / office / street) × mixing (Hindi-heavy /
  balanced / English-heavy). `gym/asr_noise.py` and the Whisper augmentation already have the noise axis.
- **FTR latency:** log the time from Deepgram `Finalize` to the final transcript per turn in the session and
  report p50/p80 on the Control tower page.
- **Gym:** add a `negation_flip` corruption to the ASR noise channel and a `negates_readback` buyer trait, so
  the conflict lock gets tested against "no" as well as numbers.

### P4b. Telephony with operator failover
SquadStack buys telephony from four Indian operators and fails over between them. For Asha, start with
**Exotel** (the most common in that list; check its current docs for bidirectional WebSocket audio
streaming), write it as a transport adapter behind the existing `on_audio` / `send_audio` interface, and give it
the same fallback-chain and circuit-breaker pattern as `ChainLLM`.

### P4. Telephone-grade ASR evaluation (8 kHz μ-law)
*Today:* live audio is 16 kHz browser audio; Whisper training band-limits to 8 kHz, but the Deepgram config
study ran on clean clips.
*Do:* re-run [training/asr/eval_deepgram.py](../training/asr/eval_deepgram.py) and `eval_real.py` with a
μ-law 8 kHz round trip plus packet-loss simulation, and add **semantic / entity accuracy** as the headline
metric (SquadStack reports semantic WER for this reason). This must happen before any Exotel/Twilio adapter.

### P5. Supervisor guard on the live reply
*Today:* [training/rules.py](../training/rules.py) `check_turn` only runs offline, to build training data.
*Do:* run the same checks on the streamed reply **before TTS** (they're regex, so microseconds): on
`wrong_readback`, `quoted_price`, `special_token_leak` or `broke_character`, drop the segment and regenerate
once, or fall back to a safe template. One rule set then serves as training filter, eval metric and live
guardrail. Log every block, because those blocks are the edge cases humans should review.

### P6. Parallel reasoner with tools (Decagon split, VANI search pivot)
*Do:* when the instant track detects a product the catalogue doesn't know, or a pivot, the background track
calls `search_catalog` (later a real search API) and pushes the result in as a hint for the *next* turn. The
talker covers the gap with a filler. This keeps tool latency off the voice path, which is the main point of
Decagon's two-layer design.

### P7. Pre-call context pack
VANI uses viewed products, images and specs before it asks anything. Add `context.viewed` to the buyer
playbook and gym scenarios, pre-fill slots marked `unconfirmed`, and change the first question to a
confirmation ("aap 4 inch PVC pipe dekh rahe the, wahi chahiye?"). Measure turns-to-qualify; this should cut
1-2 turns per call.

### P8. Live A/B engine
The gym A/B is paired and offline. Add `config_variant` (a hash of prompt + parameters) to every call
record, randomly split live calls between two variants, and report qualification and audit-verified rates per
variant in the Analytics page. That is SquadStack's "A/B testing engine".

### P9. Trainer mode, Hyperbound-style
- **Validity test (most important):** simulate reps at three skill levels (discovery-first, average,
  price-first and pushy) against each persona. A persona is valid only if skilled reps uncover more hidden
  facts and get higher `interest` and better outcomes than pushy reps. Without that test, a trainee can't
  trust the scorecard.
- **Deterministic metrics in the scorecard:** talk ratio, longest monologue, questions before the first
  pitch, time to first price mention (from `speech_metrics`), next to the LLM rubric.
- **Persona generation:** create new personas from real seller-call transcripts (pain points, objections,
  budgets) instead of hand-writing three.

### P10. Per-phrase pace (Chord pattern)
Bulbul has one pace per request. Asha already segments replies, so send the **read-back segment** ("2,500
meter, sahi hai?") with pace 0.9 and everything else at 1.1. Check it with the existing round-trip
intelligibility test in `scripts/bench_tts.py`.

---

## 5. Target architecture for Asha

```
 PRE-CALL   context pack (viewed products/specs) ─► pre-filled unconfirmed slots
            compliance gate (window, DND, consent line)                         [P7]
 ───────────────────────────────────────────────────────────────────────────────────────
 LIVE       mic/SIP 8 kHz ─► Silero VAD ─► ┌ Smart Turn (audio) ┐
                                           ├ LiveKit EOU (text) ┼─► fused P(end) ─► commit turn   [P1]
            Deepgram / fine-tuned Whisper ─┘ rules (unit pending)┘
                         │
            INSTANT TRACK (<5 ms): parser · catalogue · conflict lock · grounding
                         │                         ▲ hints
            TALKER (Sarvam-105b-conv) ─► SUPERVISOR (rules.py live) ─► pace-aware TTS   [P5][P10]
                         │                         │ block/regenerate
            REASONER TRACK (async): state LLM · search tool · calibrated confidence     [P6][P3]
                         └─► below threshold → WhatsApp / human with context
 ───────────────────────────────────────────────────────────────────────────────────────
 POST-CALL  audit (2nd model) · scorecard (Outcome/Sentiment/Execution) · outcome labels [P2]
            config_variant A/B report                                                    [P8]
 ───────────────────────────────────────────────────────────────────────────────────────
 LEARN      gym (+8 kHz channel [P4], +rep-skill sims for trainer [P9])
            outcome-weighted SFT · outcome-paired DPO · ASR fine-tune on audit mismatches
            calibrate confidence threshold · promote the winning variant
```

**Suggested order:** P5 (an afternoon, immediate safety win) → P4a negation/number taxonomy (cheap, closes a
blind spot) → P1 (largest call-feel improvement) → P3 + P2 (turn the data you already have into trustworthy
autonomy) → P4 + P4b before telephony → the rest.

---

## Sources
- IndiaMART corporate blog, "1 Lakh Calls a Day": https://corporate.indiamart.com/2026/06/23/1-lakh-calls-a-day-inside-indiamarts-massive-agentic-ai-deployment/
- CIO&Leader on IM VANI: https://www.cioandleader.com/indiamart-and-squadstack-deploy-vani-as-ai-handles-over-100000-b2b-conversations-daily/
- SquadStack, "Why voice AI trained on millions of Indian sales calls wins": https://www.squadstack.ai/blog/why-voice-ai-trained-on-millions-of-indian-sales-calls-wins
- SquadStack multilingual agents: https://www.squadstack.ai/en/voicebot/multilingual-ai-agents
- SquadStack Arth V2 benchmark post: https://www.squadstack.ai/blog/arth-v2-speech-recognition-india
- SquadStack public HF Space: https://huggingface.co/spaces/Squadstack/asr-demo-public
- REA: https://github.com/morluto/rea
- Sarvam voice-agent models: https://docs.sarvam.ai/voice-agents/build/models.md
- Sarvam LiveKit production notes: https://docs.sarvam.ai/api/integration/livekit-production-best-practices
- Decagon Voice 3: https://decagon.ai/blog/voice-3 · agent architecture: https://decagon.ai/modules/agent-architecture
- Sierra τ-bench: https://github.com/sierra-research/tau-bench · https://sierra.ai/de/blog/benchmarking-ai-agents
- Retell turn-taking: https://www.retellai.com/blog/turn-taking-voice-ai-hidden-problem
- LiveKit turn detector: https://docs.livekit.io/agents/build/turns/turn-detector · https://livekit.com/blog/using-a-transformer-to-improve-end-of-turn-detection
- Pipecat Smart Turn v3: https://huggingface.co/pipecat-ai/smart-turn-v3 · https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/
- Gnani.ai: https://gnani.ai
- Hyperbound vs Second Nature (vendor-written): https://www.hyperbound.ai/blog/ai-sales-roleplay-comparison
