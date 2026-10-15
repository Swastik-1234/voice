# Demo walkthrough (about 6 minutes)

Setup: Chrome, headphones, http://localhost:8765. Check the Control tower page says "All providers healthy"
(Sarvam has credit).

## 1. The problem, 20 s (on the Practice call page)
"New executives learn on real suppliers and burn leads. This lets them practise on an AI supplier first, and get
scored against one standard."
Point at the five supplier cards (difficulty chips) and the brief on the right: goal = meeting at a specific time,
plus the plan cheat-sheet (assumed: Rs 2,999/month + GST, 3-month minimum).

## 2. A bad call, ~1 min: show that the AI pushes back
Pick **Sunil (angry, burned before)**. Start the call. He picks up: "हाँ, कौन? … फिर से कोई कंपनी वाला?"
Do what a new executive does:
- "Sir, main Rahul IndiaMART se, hamara Basic plan bahut accha hai, 30 BuyLeads, verified badge, visibility…"
  (a long pitch, no questions)
- When he complains about fake leads: "Nahi sir, IndiaMART pe aisa nahi hota."

Show: patience drops on the mood meter; he gets curt, then hangs up. The scorecard appears: low score, your own
words quoted, "instead of … try …", and the reveal of what he was hiding (old plan sent tiny orders from other
states).

## 3. A good call, ~2 min: same persona, different technique
Start Sunil again.
- "Namaste sir, Rahul IndiaMART se. Do minute hai aapke paas?"
- He's angry: "Sorry sir, pichli baar jo hua uske liye maafi. Kya problem aayi thi exactly?"
- Listen. Then: "Ab aap minimum quantity aur state ka filter laga sakte hain, sirf Gujarat-Maharashtra ke bulk buyers."
- Price: "Teen hazaar mahine ka, teen mahine baad kabhi bhi band."
- Close: "Kal shaam chhe baje bees minute? Hamare area manager filters set kar denge, koi commitment nahi."

Show: interest rises, the checklist ticks (real need ✓, hidden objection ✓, plan explained ✓, meeting asked ✓), he
confirms the time and the call ends as **meeting booked**. Scorecard: higher score, strengths, one thing to
practise next.

Also point out: you can interrupt him mid-sentence and he stops (barge-in), and one-word answers work.

## 4. Why the scores can be trusted, 1 min (Quality page)
"Before any human used it, simulated expert and weak trainees called every persona: experts got 6/10 meetings,
weak 0/10; scores 58 vs 18. These runs caught real bugs: a persona ending a call mid-question, and an evaluator
crediting questions that were never asked." The overall is computed from weighted criteria in code, and every
quote is checked to be the trainee's own words.

## 5. Under the hood, 1 min (only if asked)
- Latency panel: ~1.2-1.5 s per reply.
- Call library: recording + transcript + scorecard for every session, so a senior trainer can review.
- docs/PROMPTS.md: every prompt, generated from the code, with what changed and why.

## Backup if something fails live
- Mic/STT trouble: show a saved practice call in the Call library and its scorecard.
- Voice provider out of credit: calls fall back to Groq (replies) and an on-device voice automatically; say so.
