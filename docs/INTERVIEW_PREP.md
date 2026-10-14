# Interview prep: questions you are likely to get, with answers grounded in this repo

## The 60-second pitch
"I built a Hinglish voice agent for IndiaMART-style sales calls from the orchestration layer up: my own
streaming pipeline, turn-taking, barge-in and state tracking. What makes it different is that I can **measure and
improve** it. A simulation gym plays ground-truth buyers through an ASR error model calibrated on errors I saw live,
and every change is judged against that. It found real bugs: Deepgram keyword boosting turned 'piece' into 'Pipe',
and the agent silently accepted a misheard quantity after the buyer had confirmed it. Fixing them moved quantity
accuracy from 51% to 71% at the STT and from 87% to 93% end to end. Then I used the same gym to generate verified
training data and distilled the production agent into a 4B model with SFT and DPO, which runs offline on a laptop."

## Architecture and latency
**Q: Why not a platform like Vapi/Retell or a framework like Pipecat?**
They hide exactly the parts that decide quality: endpointing, barge-in, what the LLM sees per turn. Owning
~600 lines of orchestration let me add Hinglish-aware endpointing, near-field gating, the confirmed-entity lock,
and the gym that drives the *same* code path. Vendors are still used where they're commodities (STT/TTS/LLM), behind interfaces.

**Q: Walk me through the latency budget.**
Voice-to-voice ≈ endpoint wait (400 ms, or 1.1 s after an incomplete phrase) + LLM first token (~250 ms on Sarvam)
+ TTS first audio (~170 ms) + network. Live p50 ≈ 0.6 s on your own test call. The levers: stream LLM → TTS by phrase,
keep the TTS socket warm, keep anything slow (state extraction) off the voice path.

**Q: How do you know the caller has finished speaking?**
Two signals: VAD silence, and the transcript having stopped changing (robust to fans and TV). The silence budget
depends on *what* was said: "rate kya hai aur…" or "mujhe 500…" (number, no unit) earns a longer wait. If we commit
too early and the caller keeps talking, the turn is undone once and merged. The upgrade path is a small trained
semantic turn-detector model.

**Q: How does barge-in work, and what about false barge-ins?**
Speech while the agent is talking stops TTS and clears the browser's audio queue, and the history keeps only the
words actually played (from TTS word timestamps). To avoid false triggers it needs ≥2 real STT words: not a
backchannel ("haan", "hmm"), not an echo of the agent's own sentence (fuzzy match), and not a quiet
background voice (word energy vs. the caller's learned level).

## Reliability
**Q: What happens when a provider rate-limits or hangs?**
Each role is a fallback chain: Sarvam → Groq for the talker. A 429 trips a circuit breaker (30 s, or 30 min for daily
quotas). Requests fail fast (8 s to first token, 20-30 s per request, 120 s for long judge JSON), and a client-side
limiter keeps us under Sarvam's requests/minute. Deepgram auto-reconnects with a timestamp offset. All of these came
from real incidents: silent calls on Groq's free tier, a hung batch job caused by the SDK's default 600 s timeout.

**Q: How do you prevent hallucinated prices or promises?**
Scope guardrails in the prompt, a closed knowledge base, a deterministic rule checker (quoted price in buyer
mode = violation), and the judge's "accuracy" criterion. IndiaMART additionally runs a post-call audit with a second
model; this repo has the hook for that (stereo recordings, re-score script).

## Evaluation and training
**Q: How do you evaluate a voice agent without real customers?**
Ground-truth simulated buyers, an ASR error channel calibrated on observed errors, and entity-level metrics
(quantity value+unit, product, city) plus an LLM judge with mandatory timestamped evidence. Same seed = same 30
scenarios, so before/after comparisons are paired. Limitation: simulated buyers aren't real ones, so I'd validate on
replayed real calls next.

**Q: Why SFT then DPO, and what's the reference model in DPO?**
SFT teaches the format and behaviour from verified teacher turns (rejection sampling: only dialogues that succeeded
against ground truth AND passed every rule). DPO then fixes the student's *own* failure modes: pairs come from its
own samples on the hardest prompts (conflicts, missing units, confusable products). The reference must be the
**SFT model**; otherwise the KL term pulls the policy back toward the untrained base.

**Q: Why fine-tune Whisper when Deepgram exists?**
Measured: Deepgram nova-3 got 51-71% quantity accuracy on spoken Hindi numbers ("साढ़े चार हज़ार" → "₹4.00").
Base Whisper-turbo got 32%. Quantities are exactly what IndiaMART says its bot gets wrong. The fine-tune targets that,
and it is evaluated on *different* TTS voices than training, scored on entity accuracy.

**Q: What would you do with IndiaMART's real data?**
Replace synthetic ASR data with real call audio and human corrections; train the turn detector on real pauses;
fit the gym's buyer simulator on real transcripts; use human-handoff outcomes as reward signal for DPO.

## Newer questions you can now answer with data
**Q: Did fine-tuning actually help, end to end?**
Yes for SFT: on the same 20 simulated buyers, the on-device 4B student went from **40% to 70%** fully qualified
leads (quantity read-back 90% → 100%, stacked questions 74% → 37%). DPO v1 (79 pairs) did **not** generalise
(held-out reward accuracy 0.50). I scaled it with judge-free, rule-based pairs (171) for v2. I reported the null
result rather than hiding it.

**Q: How did the fine-tuned Whisper do on a real person?**
On my own voice (25 free-form lines): base Whisper got 12% of quantities right, ours **84-88%**, Deepgram 92%.
The synthetic test said 100%, and the gap is template overfitting (it sometimes produces training-style phrases).
So Deepgram stays the cloud STT, and ours is the on-device STT, where the alternative is 12%.

**Q: How do you catch errors the live agent makes?**
A **post-call audit**: a second transcription of the full recording (Deepgram batch with full context, or our
Whisper on-device) re-extracts quantities. If the lead's quantity isn't supported, the lead is flagged for
review before reaching sellers. It caught a live 20,000 that should have been 2,500.

**Q: How do you make turn-taking feel human?**
Endpointing depends on what was said; barge-in needs confirmed words; and an **instant acknowledgement**
("जी…", "अच्छा…" pre-synthesised in the agent's voice) plays ~0.4 s after the caller stops, masking the ~1.5 s
the LLM and TTS need. A leading "जी," in the LLM reply is stripped so it is never said twice.

**Q: What broke in production-like conditions?**
* The local LLM server crashed with an adapter loaded: MLX streams are per-thread, so I rebuilt it as a
  single-thread scheduler with token-level priority for voice turns.
* Abandoned requests kept generating after client timeouts, and the server ground to a halt under memory
  pressure. Fixed with job cancellation on disconnect.
* PyTorch (Kokoro) and MLX (Whisper) segfault in one process on macOS, so each ML runtime runs in its own service.
* Switching TTS to Sarvam Bulbul made calls feel broken. Replaying the caller's recorded mic audio through the
  pipeline (`scripts/replay_call.py`) found three causes, none of them the LLM: (1) MP3 fragments decoded one by
  one put gaps every 0.36 s, so I switched to raw PCM; (2) Bulbul holds a short sentence until 60 characters
  arrive, so I flush per sentence (first audio 2.0 s → 0.55 s); (3) streaming STT sometimes never emits a lone
  "हां", so the call sat silent for 23 s. Now: finalize when VAD ends with no words, then a batch re-recognition of
  that clip. Plus: a turn cut mid-sentence is merged back if the next word starts within 0.8 s.
* A benchmark that repeated one sentence said MPS was 2x faster than CPU for TTS. On unseen sentences it was
  3x *slower*. Benchmarks now use varied inputs.

## Numbers to remember
* Quantity accuracy at STT: 51% → 70.6% (config fix). Gym end to end: 86.7% → 93.3% (conflict lock).
* Full qualification: Groq 31.6% → Sarvam 80% → 83.3%. Judge 73 → 84 → 90.
* Local first token: 2.5 s → 0.7 s via KV prefix caching.
* On-device student: lead qualification 40% → **70%** after SFT.
* Real-voice quantity accuracy: base Whisper 12% → **ours 84-88%** (Deepgram 92%).
* Instant acknowledgement at **~0.4 s** after the caller stops; full reply ~1.5-2 s.
* IndiaMART VANI: ~1 lakh calls/day, ~95% automated, +20% conversion vs humans (company-reported).
