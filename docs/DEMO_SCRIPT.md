# 5-minute demo script (screen-record this)

**Before recording:** run `scripts/start_all.sh`, open Chrome at http://localhost:8765, put on headphones,
close noisy apps. Keep [docs/RESULTS.md](RESULTS.md) open in a second tab.

## 0:00 - 0:30 | The pitch (talk over the home page)
"IndiaMART's own voice bot, VANI, handles about a lakh calls a day. Its three public failure modes are misheard
quantities, similar-sounding products and names. I built a Hinglish voice agent from the orchestration layer up,
plus a simulation gym that measures and trains it against exactly those failures."

## 0:30 - 2:00 | Live call: 📦 Buyer qualification → Anita ji
Say, one line at a time:
1. "Haan ji boliye."
2. "Mujhe overlock silai machine chahiye." → *point at the Live state panel filling in*
3. "Paanch sau." → **she asks for the unit** (number with no unit)
4. "Pachaas piece." → **she reads it back: "50 piece, sahi?"**
5. "Ludhiana delivery… aur… *(2-second pause)* …agle mahine tak." → **she waits through the pause** (Hinglish-aware endpointing)
6. Interrupt her mid-sentence: "Ek minute, servo motor wali chahiye." → **she stops instantly** (barge-in)
7. "Haan sahi hai, dhanyavaad." → call ends

Then show the **scorecard** (rubric with timestamped evidence) and the **post-call audit** ("verified": an
independent re-transcription agrees with the captured quantity). Point at the **latency panel**.

## 2:00 - 3:00 | 🎯 Trainer → Ramesh Patel (hard)
Pitch badly for 20 seconds ("Sir TrustSEAL le lo, 55,000 ka, bahut leads milenge…"), let him get impatient,
end the call, then show **"What Ramesh was hiding"**: a budget of ₹40k, a bad experience with irrelevant leads,
and the real need for bulk garment buyers. "The rep never asked, so the scorecard shows exactly what discovery missed."

## 3:00 - 4:15 | The engineering story (RESULTS.md tab)
* **Gym, same 30 scenarios:** full qualification 32% (Groq) → 80% (Sarvam) → **83%** with the confirmed-entity
  lock; quantity accuracy → **93%**.
* **STT:** keyword boosting made Deepgram hear "पीस" as "Pipe"; fixing the config raised quantity accuracy from
  51% to 71%. **Fine-tuned Whisper on my real voice: 12% → 88%.**
* **Failures caught:** SFT v1 leaked special tokens and my metric missed it, so I added the rule and an
  assertion that aborts training. The DPO judge silently failed on rate limits, so pairs from failed judge
  calls are dropped rather than guessed.

## 4:15 - 5:00 | Fully on-device (http://localhost:8766)
"Same agent, no cloud: our fine-tuned Whisper, the trained 4B student on MLX, Kokoro TTS, all on this
MacBook." Make one short call. Close with the honest limitations: synthetic gym buyers, the DPO null result,
template overfitting in ASR, and what I'd do with IndiaMART's real call data.
