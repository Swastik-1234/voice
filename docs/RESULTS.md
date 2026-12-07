# Results log (measured, including the failures)

All gym numbers use the same 30 held-out scenarios (seed 101), so before/after comparisons are paired.
Training data comes from different seeds (202, 303, 404), so the evaluation scenarios are never trained on.

## 1. Talker model choice ([scripts/bench_llm.py](../scripts/bench_llm.py))
| Model | First token | Hinglish quality |
|---|---|---|
| Sarvam 105b-conversations | 205-440 ms | Best: correct gender agreement ("confirm kar **leti** hoon"), natural confirmations |
| Groq qwen3.8-27b | 340-510 ms | Good, concise. Free tier: 8k tokens/min, 200k/day; went silent mid-call |
| Groq gpt-oss-20b | 350-600 ms | Form-like ("(piece, litre, etc.)"), markdown |

## 2. Agent quality in the gym ([gym/](../gym))
| Same 30 scenarios | Groq qwen | Sarvam | Sarvam + conflict lock |
|---|---|---|---|
| Full qualification | 31.6% | 80.0% | **83.3%** |
| Quantity accuracy | 47.4% | 86.7% | **93.3%** |
| Calls with Hindi number words, qualified | – | 60% | **80%** |
| Calls where the buyer corrected the agent, qualified | – | 60% | **90%** |
| Judge mean | 73.1 | 83.7 | **90.4** |

*The conflict lock* came from a failure the gym surfaced: the buyer confirmed 150, a later utterance was
misheard as 450, and the agent silently accepted it. Now a confirmed entity can only change through an
explicit question.

## 3. Speech recognition on Hinglish B2B quantities
**Deepgram nova-3 configuration study** ([training/asr/eval_deepgram.py](../training/asr/eval_deepgram.py), 150 held-out clips, 8 Cartesia voices):

| Config | Quantity | Product | City | "Pipe" hallucinations |
|---|---|---|---|---|
| smart_format + all keyterms (original live config) | 51.5% | 85.5% | 97.1% | 27 |
| smart_format, no keyterms | 66.2% | 71.1% | 94.2% | 0 |
| **numerals + safe keyterms (now live)** | **70.6%** | **85.5%** | **97.1%** | **0** |

Boosting "PVC Pipe" made the recogniser hear "पीस" (piece) as "Pipe". Removing generic words from the boost
list fixed it without losing product recall.

**Whisper large-v3-turbo + LoRA** (2,000 synthetic clips, Kokoro + MMS voices, telephone/noise/speed augmentation):

| Test set | Base quantity | Fine-tuned quantity | Base CER | Fine-tuned CER |
|---|---|---|---|---|
| 150 template sentences, unseen Cartesia voices | 38.2% | 100% | 0.457 | 0.000 |
| **Real human voice, 25 free-form sentences** | **12%** | **84%** | 0.446 | 0.298 |

**Real voice, all systems:** Deepgram (production config) 92% quantity accuracy, CER 0.191;
base Whisper 12%; fine-tuned Whisper 84%.
* The fine-tune transfers to a real speaker (12% → 84%), but far less than the synthetic "100%". That is the
  real generalisation gap, and it is caused by **template overfitting**: it sometimes produces training-style
  phrases ("15 piece" for "1500 piece", "55 meter reseller").
* **Deepgram stays the production STT** (92%). On natural speech with `numerals=true` it keeps "पांच सौ" as
  words, which our parser converts. The fine-tuned Whisper is the on-device STT (base Whisper: 12%).
* Converted to MLX (LoRA deltas baked into the MLX turbo weights, [training/whisper_lora_to_mlx.py](../training/whisper_lora_to_mlx.py)): **88%** on the same real recordings. It is now the on-device STT.
* Next step: train on natural, non-template sentences (e.g. gym caller lines) plus real recordings.

⚠️ **Caveat, stated plainly:** 46 of the 150 test sentences also appeared in training (spoken by other voices),
and all sentences come from the same 9 templates. The fine-tuned model is exact even on the 104 unseen
sentences, so it learned the *pattern* (Hindi number words → digits, product names in Latin script), not
just the strings. But this test is in-distribution and does not prove robustness on real calls. The
real-voice test ([web/record.html](../web/record.html), free-form lines taken from gym dialogues) is the
number that counts.

## 4. SFT: a failed run, how it was caught, and the fix
**v1:** train loss 0.55, eval loss 1.28. The rule checker first reported 89% clean replies, **but 80% of
samples began with leaked special tokens** (`</tool_call>`).
* *Why the metric missed it:* no rule for leaked special tokens. **Added** `special_token_leak`, which
  rescored v1 to **0% clean**.
* *Root cause:* Unsloth auto-enabled padding-free training, which misaligned the "train on responses only"
  mask. A second mismatch: Qwen3's chat template inserts an empty `<think></think>` block during
  training that the Instruct model never sees at inference.
* *Fix:* padding-free and packing off, template rendering stripped of the think block, and a
  **pre-training assertion that decodes the trained-on tokens** and aborts if they aren't exactly the
  agent's replies. After 10 steps of the fixed run: no leaked tokens, 5/8 clean vs 2/8 for the base model.

**v2 (full run):** see section 7.

## 5. On-device latency (Apple M4, 16 GB)
| Component | Measured |
|---|---|
| Qwen3-4B (MLX 4-bit), first token, cold prompt | 2.5 s |
| ... with KV prefix cache across turns (~85% of tokens reused) | **0.7 s** |
| Kokoro-82M Hindi TTS on **unseen** phrases: CPU (8 threads) median | **0.58 s** (short "जी," 0.34 s) |
| ... on Apple GPU (MPS) | 1.9 s (recompiles per input shape) |
| Whisper-turbo (MLX), per utterance | ~1.0 s |

**Benchmark lesson:** an early test repeated one sentence and showed MPS as "2x faster". With realistic,
never-seen phrases MPS was 3x *slower*. Benchmarks now use varied inputs.

## 6. Running with both premium providers out of credit (Sarvam + Cartesia)
At boot the server probes every provider. Out-of-credit ones are skipped for an hour, the talker falls to Groq
qwen-27B, and the voice falls to on-device Kokoro with replies generated **in Devanagari** (Kokoro pronounces
Roman Hinglish with an English accent).

| Simulated call, median | Before fixes | After |
|---|---|---|
| Caller stops → agent speaks | 4.7 s | **1.7 s** |
| TTS first audio | 1.7-2.9 s | **0.35-0.47 s** |
| LLM first token | 1.8 s (failed Sarvam attempt first) | **0.29-0.64 s** |

## 7. SFT v2 (fixed)
| Held-out turns (27) | Base Qwen3-4B | SFT v1 (broken) | **SFT v2** |
|---|---|---|---|
| Clean replies (all rules incl. leaked tokens) | 74% | 0% | **100%** |
| Eval loss | – | 1.28 | **0.49** |
| Leaked-token samples among 600 DPO candidates | – | 80% | **0%** |

## 8. DPO on top of SFT
| | Value |
|---|---|
| Preference pairs | 79 (27 rule-violation, ~52 judge-ranked; 87 judge failures **dropped**, not guessed) |
| Train loss | 0.69 → 0.53 |
| Held-out reward accuracy / margin | **0.50 / -0.03** (8 held-out pairs) |
| Clean replies on held-out turns | 26/27 (SFT: 27/27) |

**Finding:** with 79 pairs DPO fit the training preferences but did **not** generalise. The bottleneck was
judge capacity (free-tier quota), not the method. An earlier build that silently used the default order for
failed judge calls would have trained on up to 70 *random* preferences; that bug was caught and fixed first.

## 9. End-to-end: does the trained student make better calls? (on-device, paired)
Same 20 simulated buyers (seed 101), same local simulated caller and state tracker; only the talker changes.

| On-device Qwen3-4B (MLX 4-bit) | Base | **+ SFT** | + SFT + DPO v2 |
|---|---|---|---|
| Leads fully qualified | 40% | **70%** | 65% |
| Quantity accuracy | 65% | **75%** | 70% |
| City accuracy | 65% | **95%** | 95% |
| Quantity read back | 90% | **100%** | 100% |
| Correct escalation | 75% | **90%** | 90% |
| Turns asking more than one question | 74% | 37% | **34%** |
| Buyer says numbers in Hindi words | 25% | **50%** | – |
| Buyer gives a number without a unit | 40% | **80%** | – |
| Vague requirement | 0% | **50%** | – |

SFT on 352 verified teacher turns (from 56 calls that succeeded against ground truth) lifts full qualification
from 40% to 70%. It is the default on-device model. The cloud teacher (Sarvam 105B) is at 83% on the 30-scenario eval.

**DPO v2** (171 pairs: 92 judge-free rule-based + 79 verified; held-out reward accuracy 0.55, margin +0.12) made
replies shorter and more focused (15.6 vs 18.3 words/turn, 34% vs 37% multi-question turns) but did not raise
qualification (65% vs 70%, one lead out of 20: within noise). **SFT remains the on-device default.** The
bottleneck for DPO is preference-data volume, not the method.

## 10. Voice: Sarvam Bulbul vs on-device Kokoro ([scripts/bench_tts.py](../scripts/bench_tts.py))
Round-trip test: speak a sentence containing a quantity, transcribe it back with Deepgram, check the quantity survives.

| Voice | First audio | Quantities understood | Accent |
|---|---|---|---|
| Kokoro-82M (on-device, CPU) | 0.35-0.6 s idle; 2.6-7 s under load | 7/8 (Hindi number words) | non-native |
| Sarvam Bulbul v3 "neha", Hindi number words | ~0.46 s | 8/16 | native Hindi |
| **Sarvam Bulbul v3 "neha", digits** | **~0.46 s** | **11/16** | **native Hindi** |

**Decision:** Bulbul is the live voice (native accent, ~0.3 s first audio in calls), with the LLM instructed to write
Devanagari words plus digit quantities for it. Kokoro stays as the automatic fallback. Live call with Sarvam
brain + Bulbul: LLM first token 0.23-0.28 s, TTS first audio 0.26-0.34 s, full reply ~1.3 s, acknowledgement ~0.4 s.

## 11. Live-call fixes, A/B on the gym (2026-10-15)
Before (commit f953520) vs after (8b3ebbf): same seed 101, same Groq simulated buyer, Sarvam talker. The "after" run lost
11 of 20 dialogues to Groq rate limits, so this is the 9 scenarios both runs completed (paired, small sample):

| metric | before | after |
|---|---|---|
| full qualification | 4/9 | 5/9 |
| quantity correct | 6/9 | 8/9 |
| city correct | 7/9 | 8/9 |
| quantity confirmed | 4/9 | 6/9 |
| ASR quantity error recovered | 0/9 | 4/9 |
| judge mean | 79.6 | 90.7 |

Directionally better on every entity metric, mainly from the grounding check and context-aware hints. It needs a
full 30-scenario rerun when Groq quota allows.

## 12. Real human Hinglish speech: Deepgram Hindi vs auto-language mode (2026-10-16)
132 real code-switched clips, 22 speakers, from one shard of agarwalayushi/hinglish (CC BY 4.0; NPTEL tutorials, long
English-heavy sentences). [training/asr/eval_real_hinglish.py](../training/asr/eval_real_hinglish.py)

| | multi | hi (live) |
|---|---|---|
| CER | **22.8%** | 23.7% |
| English words kept in Roman | **80%** | 71% (partly transliterated: "नेस्टेड") |
| Empty transcripts | 1 | **0** |

On long English-heavy speech, multi is marginally better. On what decides calls, hi wins clearly: lone short answers
6/6 vs 0/3, quantities 85% vs 76%, no spurious "₹". Kept hi; practice calls now boost the trainee's pitch vocabulary
(BuyLeads, subscription, verified, GST, meeting…) as keyterms.

## 13. Turn detector + colloquial Hinglish customer turns (2026-10-16)
Added 2,694 customer turns from ankitdhiman/colloquial-hinglish-conversations (fillers, restarts, code-switching;
licence not stated, prototype use only). On the new, harder held-out set (4,032 examples):

| | old detector | retrained |
|---|---|---|
| accuracy | 87.8% | **91.4%** |
| says "finished" mid-sentence | 13.7% | **8.9%** |

"हां" after a question: p(done) 0.81 → 0.90, so it now takes the 200 ms fast path.

## 14. Recommendations from the industry reverse-engineering pass (docs/INDUSTRY_DESIGN.md), status 2026-10-18
| Item | Status |
|---|---|
| P1 learned end-of-turn | done: trained Hinglish text detector (91.4%); audio Smart Turn not added |
| P4a flipped negations | done: read-back guard (explicit "नहीं/galat" → ask for the correct value; lone low-confidence "हां" → ask "हाँ या नहीं?"), `flipped_negation` error in the gym ASR noise channel |
| P4a FTR latency | done: Finalize → final transcript logged per turn (`ftr_ms`); first sim call 95–286 ms (SquadStack reports 67 ms for Arth V2) |
| Vapi call control | done: silence check-in after 9 s, polite close after a second silence, 10-minute cap, phrased per role |
| Vapi phrase lists | done (§ commit 529afe1) |
| P9 trainer validity | done: expert/weak simulated trainees; randomised personas |
| P5 live guard | done for practice calls (2026-10-20): the persona rules that filter training data now check every supplier phrase before it is spoken (character break / AI leak, coaching the trainee, offering the meeting unasked); nothing spoken yet → regenerate once with a fix hint, else drop it. 0 false alarms on 366 simulated and 146 real supplier replies. Agent modes: grounding + seller fabrication guards |
| P8 live A/B | done (2026-10-20): `AB_EXPERIMENT=name:setting=A|B` assigns each call an arm at random (any TurnTaking field or silence_timeout_s; unknown settings are refused, not faked); the arm is stored on the call and the Analytics page compares calls, mean score, meeting/qualified rate and latency per arm, flagging arms under 30 calls |
| Evaluator consistency | partial: every scorecard records which model scored it; fallback-evaluator scores are labelled provisional. Median-of-N scoring not yet measured (needs paid evaluator calls: Groq rate limits mixed models in the test) |
| P4b Exotel transport | built and tested offline (2026-10-20): `/exotel/ws` speaks Exotel's Voicebot stream protocol (connected/start/media/stop in; media/clear out), resamples 8/16/24 kHz ↔ the pipeline, sends 320-byte-aligned ≥100 ms chunks paced in real time with a 0.3 s lead so soft pause and "clear" give the same barge-in as the browser, closes after the goodbye has played, Basic auth via `EXOTEL_AUTH`. Not yet run on a real Exotel number (needs an account); narrowband turn-taking re-tune and operator failover still open |
| P2, P3, P6, P7, P10 | open |

## 15. Simulated phone line: clean 16 kHz vs 8 kHz G.711 mu-law + 1% packet loss (2026-10-18)
[training/asr/eval_phone.py](../training/asr/eval_phone.py): real human recordings through a simulated phone line
(300-3400 Hz band, mu-law companding, 20 ms packet loss). A proxy for real lines (no echo, AGC or operator noise).

| | Deepgram nova-3 (hi, live config) | our fine-tuned Whisper (MLX) |
|---|---|---|
| Your voice, 25 lines, quantity accuracy, clean | 88% | 88% |
| Your voice, quantity accuracy, **phone** | **48%** | **88%** |
| Your voice, CER clean → phone | 19.6% → 28.3% | 31.3% → 51.7% |
| 60 real code-switched clips, CER clean → phone | 11.3% → 11.1% | – |

General speech survives the phone line; **quantities don't**: on narrowband audio Deepgram hears unit words as
numbers ("पाँच सौ piece" → "पांच सौ बीस", "बीस tonne" → "बीस 10") and returned one empty transcript. Our Whisper
was trained with telephone band-limiting, so its quantities hold (its overall CER still rises). For phone lines:
route quantity turns through our Whisper (or ensemble with Deepgram) and re-test on real 8 kHz recordings before
going live, as SquadStack's Arth V2 work suggests.

## 16. Whisper v2 on real speech: not adopted, and why (2026-10-20)
The rerun trained on **19.5 h of real speech** (11,367 clips from 16 shards of agarwalayushi/hinglish) plus the
domain clips. Domain test: quantity 99.3%, product 98.8%, city 95.7%. The real held-out score (WER 0.90 before and
after) turned out to be meaningless:
* 293 of the 300 held-out clips are `<hi>`-tagged rows, and in only **18%** of them does the transcript match the
  reference at all: the text is largely misaligned or translated, so even the untouched base model "fails".
* The `<hi>` tag was not stripped from training targets, and v2 learned to emit fragments like "omiasthi" and
  "->hi》" on real speech.

v1 stays in use. v3 trains and tests only on `<hi-en>` rows (the code-switched rows used in §12, which align) with all
tags stripped. Lesson: check a sample of reference/hypothesis pairs before trusting any "real speech" number.

## 17. Latency: where the time goes, and what changed (2026-10-20)
Live calls since the Sarvam recharge (112 turns, all modes): **voice-to-voice p50 1,215 ms, p90 1,982 ms, p99 5,693 ms**.

| Stage (p50 / p90 / p99) | ms |
|---|---|
| End of turn (silence budget + Deepgram final) | 465 / 582 / 1,957 |
| LLM first token (Sarvam-105b) | 282 / 515 / 1,290 |
| Voice first audio (Bulbul v3) | 362 / 495 / 1,065 |

Bulbul measured directly (`scripts/bench_tts_latency.py`): socket connect + config 155-300 ms, then ~310 ms to first
audio **whatever the text length** (a 9-character clause and a 95-character pair of sentences both start at ~310 ms).
Recent calls already sit at that floor (p50 340-410 ms). The earlier "1 s TTS p90" came from two calls on 18 Oct
while credit was running out. What remained were **stalls**: single requests that took 5.2-6.6 s with no error, in 4
of 14 recent calls (in one the agent ended up apologising for "network" trouble).

Changes:
* **Hedged Bulbul requests:** no audio 0.8 s after the text → the same text goes to a second request; whichever
  answers first plays. A 6 s stall becomes ~1.1 s; normal turns send one request (unit-tested race, both orders).
* **Hedged LLM first token:** the talker chain waited up to 8 s on a stalled stream before falling back (live
  first-token p99 1.3 s). If Sarvam has released no text after 0.9 s (`LLM_HEDGE_S`), Groq starts in parallel and
  whichever produces the first phrase is spoken; errors still fall through at once. Normal turns are untouched
  (unit-tested; two live Sarvam replies at 214 and 384 ms, no hedge).
* **Warm voice socket:** opened when the caller starts speaking. Measured no gain when the LLM takes ≥ 200 ms (the
  cold socket opens in time); it removes connect time only when the LLM answers faster or the connect is slow. Kept:
  it is free and an idle socket still works after 40 s.
* **Practice calls: a finished question hands over in 300 ms** instead of 500 ms (turn detector p(done) ≥ 0.85 and a
  "?"; it gives 0.99-1.0 on trainee questions). Statements keep 500 ms, because trainees pause between sentences.
* **Mood in the voice:** each reply's pace follows the supplier (impatient → faster and clipped, engaged → relaxed,
  confused first-timer → slower), on top of the call's pace, which the caller can still change by asking.
* **Early drafts** now start only on final words (interim words lacked the last word or two: 0 of 8 drafts were reused).
  Still off by default: an offline replay could not measure it fairly (the replayed caller audio no longer matches a
  conversation that has diverged). Measure live: `AB_EXPERIMENT=drafts:speculate=0|1` splits calls and Analytics
  compares latency and score per arm.

What would cut more: STT is the floor of the end-of-turn wait (finals ~360 ms after speech), and Bulbul's ~310 ms
synthesis floor is the vendor's. Going well below ~800 ms would need an STT with faster finals or a
streaming-native TTS; the guide's sub-500 ms targets assume an integrated speech-to-speech stack.

## 18. Caller emotion → agent style and voice (buyer / seller calls, 2026-10-20)
The tracker already reported caller sentiment, but only to the screen. Now each caller turn is classified from the
caller's own words (instant; the tracker's sentiment is the backup): annoyed, confused, rushed or warm. The agent
gets a private style instruction (annoyed → apologise briefly, calm, no pitch this turn; confused → simpler words,
one idea, check understanding; rushed → one sentence, offer WhatsApp; warm → match the warmth, move to the next
step) and its voice pace shifts (annoyed −0.10, confused −0.12, rushed +0.10, warm +0.04). Each change is logged as
a `caller_emotion` event, visible live on the call screen. On 425 real caller lines: 11 flagged; two false
positives ("ज़रूरत" read as "ज़रूर", "दिमाग़ में" read as annoyance) fixed. Text cues only: tone of voice (pitch,
loudness) is not used yet.

## 19. Our own supplier model (persona SFT v3) as the backup when Sarvam is out (2026-10-22)
Data: 900 practice calls generated on Kaggle (Qwen3-14B-AWQ teacher on vLLM, 2x T4, 10.9 h) with the live mood
tracker updating the persona's hint every turn (a frozen mood made 40% of lines repeats; with the tracker 11%,
filtered out). Outcomes in the generated data: expert trainees 32% meetings, strong 40%, weak 2%. After the rule
filters: 5,526 persona SFT rows + the agent's 325 (repeated 6x) = 7,476. SFT: QLoRA r16, all linear layers, Qwen3-4B-
Instruct, 1 epoch (9.3 h on a T4: the prompts are ~1,300 tokens); train loss 0.20, eval 0.46. DPO skipped this round
(GPU quota; DPO v2 lost to SFT end to end). Adapter converted to MLX and fused; served on the Mac.

Speed on an M4 (16 GB): 0.7-1.0 s first token after the first turn (the call-start warm-up covers the cold ~3.5 s);
39 tokens/s. In Low Power Mode on battery it was 2-11 s / 10 tokens/s: the backup needs full power.

Validity, same simulator and judge as §6 (Groq trainees and judge, rate-limited during the run, 1 call per cell):

| | Our SFT v3 | Sarvam-105b (§6) |
|---|---|---|
| Expert: meetings / mean score | 2/5 / 40 | 6/10 / 58 |
| Weak: meetings / mean score | 0/5 / 5 | 0/10 / 18 |

Fair (weak never wins, 35-point gap) but tougher on experts than Sarvam. It is now the first backup in the talker
chain (Sarvam → our model → Groq). On-device Whisper was NOT made live: with Whisper, the 4B model and Kokoro sharing
one laptop GPU, transcripts arrived 10-20 s late; the cloud backup keeps Deepgram for hearing.

## 20. Whisper v3 vs v1 on the trainee's own voice (2026-10-22)
v3 = LoRA on 5 h of aligned real `<hi-en>` speech + the domain clips (RESULTS §16). Same 25 recorded sentences with
known quantities, clean and through the simulated 8 kHz μ-law phone line (training/asr/eval_phone.py `to_phone`):

| | v1 (in use) | v3 |
|---|---|---|
| Quantity accuracy, clean / phone | **88% / 88%** | 80% / 72% |
| Character error rate, clean / phone | 0.313 / 0.517 | **0.260 / 0.401** |

v3 transcribes general speech better (CER −17% clean, −22% phone) but loses on quantities, the costliest error for
a sales agent. v1 stays the default. Next: a v4 that mixes the real speech with more number/quantity utterances.

## 21. Fixes from the first all-backup live call (Sarvam out of credit, 2026-10-22)
Call 20261022-105709 (buyer, 3 min, Deepgram + backup brain + Kokoro): lead captured right and audit-verified, score
62 (provisional, backup judge), but voice-to-voice p50 3.0 s (vs ~1.2 s with Sarvam). Causes and fixes:
1. Our model lost the first-token race on all 15 turns: every cancelled request discarded its KV cache ("reused
   0/1,300-2,000 tokens"), so it was cold every turn and the 0.9 s hedge wait was added to every reply. Fixed: the
   local server saves the cache on cancel (now reuses ~90% of the prompt; first text 0.56 s by the third turn), and
   the chain skips a member for 4 turns after it loses twice in a row.
2. The read-back was asked 3x and the goodbye said 3x: with a streaming voice the first spoken piece was "जी,", too
   short for the repeat guard, and short replies were flushed without the check. Fixed: a short first clause is held
   until there is enough to judge, and the final flush is checked too.
3. A tag fragment ("]]") reached speech and the transcript: brackets are now stripped before TTS and in the record.
4. "10-21 s endpoints" were a measurement artefact: quiet speech Deepgram heard but the VAD missed left the silence
   clock on the previous VAD voice. The clock now follows STT word times (real waits were ~3 s).

## 22. Holding the floor: 3-state turn detector v3 + nudges (2026-10-22)
v2 only knew DONE vs not-done, and its "not done" examples were random cuts: it had never seen hesitation, so on
fragments like "मुझे वो... अं" or "देखिए बात ये है कि" it said DONE 38-52% of the time and the agent talked over the caller.
v3 learns DONE / MID / HOLDING from v2's data plus a Hinglish hesitation lexicon (app/pipeline/hesitation.py: sounds,
fillers, thinking phrases, hold requests, connectors, hedged numbers) used to generate holding fragments, and
counter-examples so it never waits without a reason (fillers at the START of a finished thought, closings like "ओके",
"बस इतना ही", introductions ending in "...से", complete conditionals "...दो तो लूंगा").

| held-out (14.5k rows) | v2 | v3 |
|---|---|---|
| cut-in on holding fragments | 0.52 | (in 0.023 overall) |
| cut-in on any mid-thought fragment | — | **0.023** |
| waits needlessly on a finished turn | — | **0.013** |
| finished turns recognised | 0.87 | **0.93** |

Policy: holding → wait up to 5 s with one short nudge after 2.2 s ("जी, बोलिए…" / supplier "हाँ, बोलो…"), then answer
the WHOLE thought as one turn; "एक मिनट रुकिए" → "जी, आराम से" at once, up to 12 s; trailing "और/लेकिन/क्योंकि" is a
safety net over the model. Harness (new pause-simulating cases): hold the floor 10/10, messy speech 10/12, no
needless waits after the fixes. Caveat: the held-out set is generated like the training set; real-voice checks next.

## 23. Turn detector on REAL pauses (Gram Vaani phone recordings, OpenSLR 118, 2026-10-23)
training/turn/mine_real_pauses.py: pauses from the AUDIO (Silero VAD), words from Whisper word timestamps. Every gap
>= 0.35 s between two words of one utterance that is followed by more speech is a moment a real speaker paused and
CONTINUED, so answering there is a cut-in. Eval set, 300 recordings, 335 such moments:

| | v2 | v3 |
|---|---|---|
| would cut in (scored DONE) | 26.6% | **14.3%** |

Real mid-utterance pauses: median 0.54 s, p90 0.70 s (max 1.18 s: the corpus is cut at longer pauses, so long
thinking pauses need longer recordings, e.g. IndicVoices). Mining with OUR fine-tuned Whisper first produced
"turmeric turmeric…", "100 meter cement": it hallucinates its training vocabulary on general speech (news reports),
so mining uses the base Whisper. Next: v4 trained on thousands of real pauses from the 100 h set.

## 24. Turn detector v4: real IndicVoices hesitations (2026-10-23)
IndicVoices Hindi (AI4Bharat, CC BY 4.0; validation + 1 train shard, 17.8 h, 6,004 conversation segments) has human-
annotated disfluencies (<uhh>, <umm>, <stammers>, breaths) at the place a speaker hesitated and went on: real
"not done yet" moments. v4 = v3 data + real hesitations (HOLDING), real mid-speech breaths (MID), real conversation
turn ends (DONE, also with their hesitations kept, so fillers INSIDE a finished thought don't trigger a wait), and
generated finished turns with an inner filler. Tested on data it never saw: IndicVoices validation (4,902) and
Gram Vaani paused-then-continued moments (335). Operating point p_done >= 0.8:

| real speech | v3 | v4 |
|---|---|---|
| cut-in on real hesitations / breaths (IndicVoices) | 19.8% | **15.3%** |
| cut-in on real pauses (Gram Vaani) | 14.3% | **7.8%** |
| real finished turns recognised | 40.4% | **70.3%** |
| needless holds on finished turns | 22.1% | **2.9%** |

The real data exposed what generated data hid: v3 would have waited on more than half of real finished turns.
Silence budgets now follow real pause lengths: p_done >= 0.85 → 200 ms, >= 0.8 → 400 ms, unsure → 800 ms (real mid-
sentence pauses p99 0.77 s), clearly unfinished → 1.1 s, holding → nudge at 2.2 s / up to 5 s. Harness: hold the floor
5/5, messy speech 5/6, no needless waits.

## 25. Real-time engine audit: barge-in, flushing, turn-taking, streaming, latency (2026-12-01)
A senior-level pass over every real-time path, judged against the reference design for phone voice agents
(stream every stage, flush on barge-in, keep only what was heard, semantic turn detection, ~800 ms voice-to-voice)
and measured with a new **real-time duplex bench** (`tests/realtime/bench.py`): the production CallSession in real
time, the trainee's REAL recorded speech through the real Silero VAD and turn detector, a Deepgram-like STT
(interims ~0.35 s behind, Finalize flushes everything heard), an LLM/TTS with set first-token/first-audio times, and
a browser model with network delay, a jitter buffer and pause/resume/clear. `tests/test_realtime.py` asserts on it.

**Defects found and fixed** (each has a test that fails without the fix):

| Found | Effect | Fix |
|---|---|---|
| Leaving a reply early (reply cap, a guard, a regeneration) never closed the LLM's HTTP stream | the provider kept generating (and billing) a reply nobody would hear, until garbage collection | streams are closed on every early exit (`aclosing` at each layer, `resp.close()`); real local SSE server test |
| The TTS socket was opened before the LLM request was sent | a fresh 160-300 ms voice connect sat in front of the LLM call | LLM request first, voice taken in parallel |
| A turn was decided on words that lacked the newest one (STT trails speech) | "…चाहिए और" was cut at "…चाहिए" depending on a few ms of timing (flaky) | re-decide on the flushed final before committing |
| Caller paused between two sentences (0.45 s) | committed after sentence 1; the reply was cut by sentence 2; two broken turns | reopen-and-merge also once the agent has started speaking (< 1.5 s played) |
| Undo of an early commit + the STT re-sending those words | duplicated text: "जी, पाँच सौ piece ही हैं। अब ये जी, पाँच सौ piece ही हैं…" | word-timestamp dedupe; the restored turn keeps its words |
| Fast barge-in needed 5 scored STT words of calibration | interrupting the opening line took 1.24 s (waited for STT words) | loudness calibrated from VAD speech frames + an absolute floor before any speech: 0.33 s |
| Audio of an interrupted reply could still be sent after "clear" | late chunks of a cut reply could play | audio generations: a new one per interruption, refused on the server, dropped by the client |
| "What the caller heard" came from the server's send clock | history after an interruption off by ~0.3 s (more on a real network) | the client reports what it actually played (segments, RTT-corrected); exact correction after the clear |
| Latency was measured when audio LEFT the server | understated what callers experience by ~100-150 ms | voice-to-voice measured at the caller's speaker (playout reports + ping/pong RTT); per-stage trace per turn |
| Client started every reply 20 ms after its first chunk, no jitter buffer | stutters on a mobile/tunnel link | `web/playout.js` (Node-tested): adaptive jitter buffer; 250 ms jitter: 27 audible gaps → 7 |
| The whole call history went to the LLM every turn | prompt grows without bound; first token slows in long calls | windowed history + digest, cut in 12-message steps so the prefix cache keeps hitting; bounded at ~9.5k chars |
| A call whose worker died stayed "live" for ever | wrong live board, no alert | reaper: closed as `worker_lost` + critical alert; its turns were already saved |

**Measured on the bench** (median of runs; 40 ms one-way network):

| Promise | Result |
|---|---|
| caller talks over the agent → agent audio stops | **0.46 s** mid-call, **0.33-0.37 s** on the opening line (was 1.24 s) |
| audio of the cut reply played after "clear" | **0** chunks |
| history = what the caller heard | within **0.02-0.06 s** of audio |
| short "हाँ" / a cough over the agent | never cuts it (a "हाँ" pauses ≤ 1.3 s, then resumes mid-word) |
| two sentences with a natural 0.45 s pause / "…और" + 1.1 s pause | **one** caller turn |
| reported voice-to-voice vs what the caller hears | **±1-5 ms** (old server estimate: 93 ms short) |
| voice-to-voice at the caller's ear, Sarvam LLM 250 ms + Bulbul 340 ms | **~1,030-1,050 ms** (live calls measured 1.29 s before this pass) |
| … with a voice whose first audio is 120 ms | **~820-840 ms**: the ~800 ms target |
| what the pipeline itself adds on top of STT + LLM + TTS vendor times | **~155-170 ms** (commit decision, first phrase, network, jitter buffer) |

Where the remaining time goes (Sarvam timings): final transcript +280 ms after the caller stops, commit +20 ms,
LLM first token +250 ms, Bulbul first audio +340 ms, network + jitter buffer +90 ms. The gap to 800 ms is the voice
vendor's first-audio time; everything we control is under 200 ms. Speculative LLM drafts were re-measured: 0 of 24
reused (the end of a turn is bound by when the STT's final arrives), so they stay off.

Endpoint budgets were lowered (complete-sounding 400 → 250 ms, unsure 800 → 550 ms, practice pitch 500 → 350 ms)
because an early commit now costs nothing audible: a caller who goes on within 0.8 s reopens the same turn.
Barge-in stays at ~0.46 s on purpose: the first-stage pause needs ~320 ms of the caller's voice so that a cough or a
"हाँ" never pauses the agent (LiveKit's default minimum interruption is 0.5 s).

## 26. From the first live call after the audit (2026-12-02): STT lag and echo
Live call 20261202-004838 (buyer, 14 turns, browser over a tunnel): voice-to-voice at the caller's ear p50 1.49 s,
p90 1.74 s. Stages (p50): Deepgram final 541 ms after the caller's last voice (the bench had assumed ~280), Sarvam
first token 310 ms (p90 523), Bulbul first audio 358 ms (p90 467). The bench's STT was recalibrated to these numbers.

* **Drafting on the interim** (`SPECULATE=1`, now the default): the reply starts on the interim words while the
  final is in flight, but only once the interim's word timestamps reach the end of the speech the VAD heard (earlier
  drafts always miss the last word), and again if words arrive while waiting for the final. Bench, live-calibrated:
  at-ear p50 **1,308 → 1,086 ms** with Sarvam timings, **860 ms** with a 120 ms-first-audio voice; 4/4 drafts reused,
  6-7 LLM requests for 4 turns (a discarded draft is closed at once).
* **The agent froze on its own echo**: 5 false soft pauses (1.3 s each) in the call, with nobody speaking. The pause
  threshold now also learns the agent's own echo while it speaks, measured like a barge-in burst (320 ms windows,
  p90, ×1.6), and no fast pause fires before ~0.6 s of echo has been heard (STT-confirmed barge-in still works). Bench
  with the agent's REAL voice leaking back at −12 dB: false pauses 1 → **0**; barge-in over that echo still stops the
  agent in **0.14 s**. At −6 dB (no echo cancellation at all) at most 2 short pauses per reply remain, each resumed.
