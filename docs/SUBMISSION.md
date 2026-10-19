# AI role-play trainer for IndiaMART sales executives

A new sales executive phones an AI that plays a **supplier**: busy, angry, price-sensitive, confused or curious.
They try to get the supplier interested in the **basic monthly plan** and agree to a **meeting**. When the call
ends, they get a **score out of 100 with evidence-backed feedback**: what they said, what to say instead, what the
supplier was hiding, and whether they uncovered it.

* Run: `.venv/bin/uvicorn app.server:app --port 8765` → http://localhost:8765 → **Practice call**
* Full prompts with change notes: [PROMPTS.md](PROMPTS.md) (generated from the code that runs)
* Architecture: [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) · Measured results and failures: [RESULTS.md](RESULTS.md)

## 1. What the prototype does

| Brief asks for | In the prototype |
|---|---|
| Spoken conversation with an AI supplier | Browser call: speech → Deepgram (Hindi mode) → persona LLM (Sarvam-105b) → Sarvam Bulbul voice, ~1.2-1.5 s replies, interruptible like a real call |
| At least two different personalities | **Five**, each with its own voice, opening line, hidden situation, hidden objection, and explicit "agrees to a meeting if / hangs up if" rules: Ramesh (busy, dismissive), Gurpreet (price-sensitive), Sunil (angry, burned by a past plan), Meena (confused first-timer), Neha (curious) |
| Score and specific feedback | Weighted rubric (opening 10, discovery 20, plan pitch 20, objection handling 20, meeting ask 20, communication 10). Each criterion has a timestamped quote of the trainee, up to three "instead of … try …" fixes, one thing to practise next, the persona's hidden information with ✓/✗ for what was uncovered, and exact speech stats (talk share, longest monologue, questions asked, interruptions) |
| (Optional) follow-up call | Not built; see §5 |

During the call the trainee sees a brief (goal plus a plan cheat-sheet) and a live **supplier mood** meter
(interest, patience) with a checklist: real need uncovered, hidden objection uncovered, plan explained, meeting
asked. Calls are recorded, transcribed and kept in a call library, so a trainer can review any session.

### Assumed plan details (stated as assumptions, per the brief)
**IndiaMART Basic Monthly:** Rs 2,999/month + 18% GST, billed monthly, minimum 3 months, then cancel any month.
- Listed above free sellers in category and city search.
- About 30 BuyLeads a month (buyer requirements the supplier can contact directly).
- Enquiry alerts on app and WhatsApp.
- A "Verified Supplier" badge after a GST/document check.
- Up to 50 catalogue products.
- BuyLead filters by category, region and minimum order quantity.

It suits small sellers with fewer than 10 useful enquiries a month. The "meeting" is a 20-minute visit or video
call with the area sales manager. All of this lives in one place (`BASIC_MONTHLY_PLAN` in `app/agent/knowledge.py`),
so the real numbers can be dropped in without touching prompts.

## 2. How the AI is made realistic (and kept honest)
* **Hidden state, gated:** each supplier has a situation, a real need and a hidden objection. They come out only
  when the trainee asks good, specific questions, which is what makes discovery practisable and scoreable.
* **Mood from a separate model:** after each trainee turn a background model updates interest and patience. The
  persona sees them as a private hint, so it gets curt, interrupts or ends the call consistently, not at random.
* **Explicit outcomes:** the persona ends with [[MEETING_BOOKED]], [[FOLLOW_UP]] (brush-off: "WhatsApp pe bhej do")
  or [[END_CALL]] (hang-up). It never proposes a meeting itself. The outcome is ground truth for the scorecard.
* **Phone realism:** max 25 words per reply; Hinglish with everyday words; a distinct Bulbul voice per persona
  (an older man for Ramesh, a young woman for Neha); a characteristic first line ("हाँ, कौन? … फिर से कोई कंपनी वाला?").
* **A consistent evaluator:** the overall score is computed in code from the rubric scores (weights above), not
  chosen by the LLM. It runs at temperature 0, with the plan facts (so wrong prices or "guaranteed orders" are
  caught) and the measured speech numbers. Discovery is capped at 2/5 if the trainee asked no questions.
  The transcript it reads labels lines TRAINEE / SUPPLIER (with "user/assistant" a judge quoted the supplier's
  line as the trainee's evidence). A code check verifies that every quoted line is the trainee's, and re-scores
  once if not.

## 3. Platform and tools

**Built as a custom Python service** (FastAPI + WebSocket, ~600 lines of call orchestration), using best-in-class
vendor models behind swappable interfaces.

| Layer | Choice | Why | Considered and rejected |
|---|---|---|---|
| Speech-to-text | Deepgram nova-3, **Hindi mode**, streaming, domain keyterms | Measured on our clips: in "multi" (auto-language) mode it returned **nothing** for a lone "हां" (0/3) and heard बीस as "This"; Hindi mode got 6/6, and quantity accuracy went 76% → 85% on 150 Hinglish test clips | Whisper (great offline, our fine-tune hits 84-88% on real voice, but ~2 s per clip on a laptop); Deepgram multi |
| Persona LLM | Sarvam-105b (conversations) | Best Hinglish in our bench (gender agreement, natural phrasing), first token 0.2-0.4 s, Indian data residency | Groq Qwen/gpt-oss: fast and cheap but the free tier ran out mid-call (8k tokens/min, 200k/day), weaker Hinglish. Kept as automatic fallbacks |
| Voice | Sarvam Bulbul v3, a different speaker per persona | Native Indian voices; ~0.5 s to first audio; reads Devanagari + digits correctly | Cartesia (good, but needs Roman Hinglish and ran out of credit); Kokoro on-device (free, offline, but non-Indian accent: users noticed immediately) |
| Turn-taking | Silero VAD + transcript stability + **our trained end-of-turn model** | Callers answer in one word; a fixed silence timer either cuts people off or feels slow. Our model (91.4% on a hard held-out set of colloquial Hinglish turns, vs 87.8% for the previous version) lets the agent reply 200 ms after a clear answer and wait on "मुझे 500…" | Vendor endpointing only |
| Evaluator | Sarvam-105b, reasoning off | ~6 s per scorecard; reasoning on timed out at 153 s | — |

**Why not a no-code voice platform (Vapi, Retell, Bland, ElevenLabs Agents)?** They are faster to stand up, and for a
first demo that's a fair choice. But every failure we hit came from a layer those platforms hide:
- The STT language mode silently dropped one-word answers.
- The TTS buffered short sentences for 1.5 s.
- An answer spoken over the agent's last syllable was discarded as a "backchannel".
- One sentence got cut into two turns.

Owning the pipeline let us measure and fix each one (replaying real call audio through it: `scripts/replay_call.py`).
It also makes the persona's mood, hidden state and outcome tags first-class instead of prompt hacks.

**Measured against a plain Sarvam "wrapper".** [baseline/](../baseline) builds the same practice call the
shortest way: Sarvam's streaming STT with its own voice detection, sarvam-105b with one system prompt, Bulbul REST
TTS, the same persona briefs, nothing else. Same supplier (Sunil), same trainee lines:

| | Plain Sarvam wrapper | This build |
|---|---|---|
| Reply speed | 4-10 s, median 7.3 s (whole reply generated, then spoken; replies queue up) | ~1.2 s, streamed phrase by phrase |
| Reply length | 450-770 characters, about a minute of speech | capped at a phone-sized turn |
| Trainee talks over the supplier | it finishes, then answers the old words in order | stops in 0.3-0.8 s, answers what was just said |
| Hidden objection and real need | volunteered in the first reply | revealed only when the trainee asks the right things |
| Feedback | one free-text opinion | weighted rubric computed in code, quotes checked against the transcript |

(Scripted comparison with recorded trainee lines; live A/B calls to follow.) It also needed one fix to work at all:
sarvam-105b's default thinking mode returned empty replies.

**Which trained models the cloud version uses.** Only one: the **Hinglish end-of-turn detector**, which is what lets
the supplier answer 200 ms after a clear "हां" and wait on "मुझे 500…". Everything else in the cloud path is a vendor
model tuned by configuration and by the code around it (prompts, persona state, guards, turn budgets, voice
trimming). The other training work serves the on-device path and phone calls, and is not needed for this prototype:

| Trained | Gain | Used in |
|---|---|---|
| End-of-turn detector (Hinglish text classifier) | 91.4% vs 87.8% | **Cloud and on-device** |
| Whisper large-v3-turbo + LoRA (Hinglish B2B speech) | quantities on real voice 12% → 88%; holds 88% on a simulated phone line where Deepgram drops to 48% | On-device; the future phone-line agent |
| Qwen3-4B + SFT, then DPO | lead qualification 40% → 70% vs the base model | On-device agent (no API cost, works offline) |

Where fine-tuning would pay off next in the cloud: (1) once senior trainers have scored 50-100 real calls, train the
evaluator on their scores; the score *is* the product, and today it varies ±8-10 points between evaluator runs;
(2) at scale, an open 8-14B model with our SFT/DPO adapters on a rented GPU, to cut per-call cost and vendor lock-in.

**Trade-offs**

| | This build | No-code platform |
|---|---|---|
| Time to first demo | Days | Hours |
| Response speed | ~1.2-1.5 s voice-to-voice, measured per turn | Similar, not tunable |
| Voice quality | Native Hindi voices, chosen per persona | Depends on the platform's voices |
| Cost per 5-minute call | Pay-per-use APIs only (STT per minute, LLM tokens, TTS characters): a few rupees at list prices, to be confirmed against IndiaMART's volumes | Platform fee per minute on top of the same model costs |
| Ease of use for trainees | One page: pick a supplier, press Call, get a scorecard | Same |
| Ease of change | Personas and plan facts are data; the rubric is a dict | Prompt editing in a dashboard |

## 4. How I would measure success

**Quality of the AI (before real trainees)**

| Metric | How collected | Ready when |
|---|---|---|
| Evaluator agrees with senior trainers | 50 practice calls scored blind by 2-3 senior trainers and by the AI | Spearman ≥ 0.7 and within ±10 points on ≥ 70% of calls; the AI is not systematically kinder or harsher |
| Evaluator separates skill | Simulated expert vs weak trainees on every persona (`python -m gym.trainer_sim`) | Gap ≥ 25 points (today: 57.8 vs 17.9, see §6) |
| Personas are fair, not pushovers | Same simulation: expert trainees should usually get a meeting, weak ones rarely | Expert ≥ 60% meetings, weak ≤ 20% (today: 60% vs 0%) |
| Persona realism | Senior executives listen to recordings: "could this be a real supplier?" (1-5) | ≥ 4/5 average; no persona below 3.5 |
| Stays in character | Automatic check: no "as an AI", no coaching, no plan details volunteered | 0 leaks in 100 calls |
| Feedback evidence is real | Automatic check: every quoted line exists in the transcript | ≥ 98% |
| Speed and reliability | Per-turn latency logged on every call; calls that broke (no reply, crash) | p50 ≤ 1.5 s, p95 ≤ 2.5 s; ≥ 95% calls with no technical failure |
| Speech recognition on trainee voices | Sample of transcripts corrected by hand | Key words (price, plan, time) right ≥ 95% |

**Business outcome (pilot with real trainees)**
- **Ramp-up:** days until a new executive reaches the team's meeting-booking rate. Compare a cohort that practises
  ≥ 10 AI calls before going live against the previous cohort.
- **First-month meeting rate on real supplier calls:** IndiaMART's CRM, practice cohort vs control.
- **Leads burned:** suppliers who ask not to be called again after a trainee's call, in the first two weeks.
- **Trainer hours per new executive**, and what seniors now spend them on.
- **Adoption and learning curve:** practice calls per trainee per week, and score improvement per criterion across
  sessions. Flat scores mean the feedback isn't landing.

**Go/no-go for real trainees:** evaluator-trainer agreement and persona realism thresholds met on 50 calls, plus a
2-4 week pilot where the practice cohort books at least as many real meetings as the control with fewer burned leads.

## 5. Assumptions and limitations
**Assumptions:** the plan price and benefits above; the trainee speaks Hindi, English or Hinglish; a meeting with
an area sales manager is the right first-call goal; IndiaMART can supply real plan facts and, later, real call recordings.

**Where it is likely to fail (and what I'd do)**
- **No call recordings were provided** (the brief mentions a folder, but none was shared). The personas, their
  objections and the rubric are therefore built from the brief, IndiaMART's public material on its plans and
  seller programmes, and objections common in Indian B2B cold calls (no time, burned before, price, confusion about
  subscriptions or commissions). This is the biggest realism risk. With recordings, the first step would be to
  transcribe them and pull out how suppliers actually phrase things, how often each objection comes up, and what
  separates calls that got a meeting. Then I'd tune each persona's wording and triggers, and the rubric weights,
  against real calls.
- **The evaluator is an LLM.** It can be lenient. A weak call that booked a meeting with easy Neha scored 72 before
  we tightened the rubric and the persona. Code-side rules (computed overall, discovery cap, plan facts) reduce
  but don't remove this. The same call can score differently on a rerun (we saw ±8 points). It needs calibration
  against senior trainers before scores carry weight.
- **Persona drift:** an LLM persona can get too agreeable or too harsh within one call. The mood tracker and
  explicit conditions help; the simulation runs before each prompt change are the regression test.
- **Speech:**
  - English sales jargon in Hindi mode can be misheard ("Scheduled" → "सुबोध"); domain keyterms fix the common ones.
  - Background noise and speakerphone echo can still trigger false interruptions.
  - Replies take ~1.2-1.5 s, slower than a human (~0.5 s).
- **Browser only, no phone line.** With a telephony provider such as Exotel (Indian numbers, call audio streamed to
  our server), the supplier could ring a trainee's mobile, which is closer to the real job and works on weak
  internet, and the same engine could make the real outbound buyer-qualification calls. The transport is isolated,
  so this is a new adapter plus 8 kHz re-tuning, not a rebuild; outbound calls to real customers also need
  calling-hours, DND and consent handling (checklist in SYSTEM_DESIGN.md §16a).
- **No follow-up call scenario:** I chose to make the first call realistic and the feedback trustworthy first.
  Follow-ups need memory of the earlier call; the persona's hidden state and outcome are already stored per call,
  so it's a natural next step.
- **Memorisable personas:** fixed details could be learned after a few calls. The "vary details" option keeps each
  persona's psychology but samples a new business, city, numbers and hidden worry per call; the wording is still
  LLM-generated around a fixed archetype.
- **Provider quotas:** the prototype runs on prepaid/free tiers. A round of simulations once exhausted the Sarvam
  credit, and live calls then fell back to Groq (replies) and the on-device Kokoro voice (non-Indian accent). Batch
  jobs now default to Groq and use paid credit only with `ALLOW_PAID_BATCH=1`. Production would use paid quotas
  with per-environment budgets and alerts.
- **Evaluator model matters:** with Sarvam unavailable, the fallback judge (Groq) is harsher and less careful about
  whose words it quotes. The evidence check catches misattribution, but its scores are not interchangeable with
  Sarvam's. A production deployment should pin one evaluator model and recalibrate when changing it.

## 6. Results so far (simulated trainees; production personas and evaluator)
Command: `python -m gym.trainer_sim --levels expert,weak --reps 2`. The trainee is an LLM: "expert" knows the
standard playbook for each reaction type (respect time, apologise, frame price, simplify, admit unknowns, ask for a
specific time); "weak" makes typical first-week mistakes (pitches immediately, long jargon-heavy turns, argues,
dodges or discounts price, vague close). It never sees the persona's hidden information.

| Persona | Expert: outcomes (score) | Weak: outcomes (score) |
|---|---|---|
| Ramesh, busy and dismissive (hard) | meeting (68); simulated trainee quit after 1 turn (4) | brushed off (28); hung up (0) |
| Gurpreet, price-sensitive (medium) | meeting (95); meeting (70) | brushed off (25); brushed off (18) |
| Sunil, angry, burned before (hard) | meeting (78); meeting (55) | brushed off (15); brushed off (25) |
| Meena, confused first-timer (medium) | brushed off (55); brushed off (15) | brushed off (15); brushed off (15) |
| Neha, curious (easy) | meeting (78); brushed off (60) | brushed off (20); brushed off (18) |
| **All** | **6/10 meetings, mean 57.8** | **0/10 meetings, mean 17.9** |

What the simulation caught and fixed along the way (each was a real defect):
1. The persona tagged a reply as the end of the call while still asking a buying question ("ये plan मेरे लिए कैसे
   काम करेगा?"), so it ended calls that were going well. Now tags on a question, or a "hang-up" without any closing
   words, are ignored in code.
2. Easy Neha proposed the meeting time herself to a weak trainee who had invented a "GrowKaro programme". Personas
   now never offer a meeting and become suspicious of made-up programmes and "100%" claims.
3. The evaluator gave 5/5 discovery to a trainee who asked no questions, and penalised an expert for not pitching
   to a supplier with no time. The rubric now counts only the trainee's own questions (capped in code), treats a
   one-line hook as the right pitch for a busy supplier, and marks criteria that never arose as not applicable.
4. With reasoning mode on, the evaluator timed out (153 s); off, ~6 s.

Caveat: these are simulated trainees, two calls per cell; outcomes vary from run to run. Real validation needs the
senior-trainer agreement study in §4 and real call recordings.
