# Research: how IndiaMART runs voice agents for sales calls

_Compiled 2026-10-13 from public sources. Vendor and company figures are self-reported and have not been independently verified._

## 1. The production system: IM VANI (built with SquadStack.ai)

- **Scale:** Replaced a manual call centre of about 80k calls/day. Now runs about **1 lakh (100k) autonomous calls/day**. Went from pilot to production in about 3 months, through a phased rollout starting with low-variable use cases.
- **Main job: buyer-side lead qualification ("sales call" = converting an enquiry into a verified, enriched lead).**
  - **Outbound callback:** A buyer searches or enquires, then VANI calls back to confirm the need and capture **product, quantity, specs and city**.
  - **Missed-call recovery:** If a seller misses an inbound call, VANI captures the requirement so the lead isn't lost.
  - **Hot-lead follow-up:** Dropped calls are flagged and re-engaged. If a call drops within 10s, it auto-redials.
  - **Discovery:** If the buyer gives no name, product or city, it runs structured discovery instead of dropping the call.
  - **Product pivot mid-call:** It queries IndiaMART's Search API and asks qualifying questions.
  - **Advisory:** It explains variants (e.g. sewing machine types, capacitors for the cement industry) and suggests a fit.
- **Context used:** products viewed, images examined, specs, city, quantity, past behaviour. Memory persists across calls *and* across channels (voice to WhatsApp).
- **Languages:** Hindi, English, **Hinglish**, Tamil and regional accents. Buyers switch language mid-call, give incomplete briefs and change requirements.
- **Known failure modes (stated by IndiaMART):**
  1. Misunderstood **quantities**
  2. Mispronounced **names**
  3. Product terms confused with **similar-sounding words**
- **Safety design:**
  - Guardrails restrict the scope of responses.
  - **Confidence threshold leads to handoff** to a human (with full context) or to a WhatsApp follow-up. It never proceeds on assumptions.
  - **Post-call audit:** A *separate model* re-transcribes the call, re-extracts specs and quantities, compares them with what was captured live, and fixes discrepancies before matchmaking.
- **Human role now:** auditing, QA, empathy-heavy cases, and **"training AI on edge cases."**
- **Reported metrics:** +20% conversion vs. humans, about 95% outcome accuracy, about 15% lower cost per confirmed lead, 75%+ connect rate vs. 50–60% for humans, 81% of listeners judged it human in a blind test.
- **Architecture notes:** multi-tenant, horizontally scaled, bots and human contact centres on one platform, integrated with lead management, telephony and WhatsApp.
- **Q1 FY27 earnings call:** Voice is now used for **buyer verification and intent understanding**. Management says most of the value is still ahead.

## 2. The other side of the business: seller subscription sales

- Revenue comes from **paid seller packages**: Mini Dynamic Catalog, TrustSEAL, Maximiser, Star / Leading Supplier, Industry Leader, and so on. Higher tiers get more weekly BuyLeads. Exact names and prices vary by source.
- When a seller clicks "Buy Now", the **IndiaMART sales team calls them**. This is classic tele-sales: pitching, handling objections (e.g. "leads quality kharab hai", "price zyada hai") and closing.

## 3. Design implications for this project

| IndiaMART reality | What we build |
|---|---|
| Buyer qualification calls are the core use case | **Playbook 1: Buyer requirement qualification**, a VANI-style agent that fills a structured lead (product, qty+unit, specs, city, timeline) |
| Seller tele-sales | **Playbook 2: Seller subscription pitch**, where the agent pitches and handles objections |
| Quantity, name and similar-sounding-term errors | **Targeted Whisper fine-tune** + entity-level evaluation (quantity/unit/product accuracy, not just WER) + read-back confirmation in the dialogue |
| Confidence-based handoff | A per-turn confidence score that triggers `handoff_to_human` / `send_whatsapp_followup` tools |
| Post-call audit by a separate model | An **audit pipeline**: offline re-transcription with a different STT, re-extraction, and a diff report |
| "Humans train the AI on edge cases" | A **simulation gym**: synthetic Hinglish buyer and seller personas stress-test the agent, failures are mined into SFT/DPO data, and the model is retrained |
| Hinglish, telephony audio | Hinglish-first prompts, 8kHz telephony simulation in evals |
| Humans still sell (seller side) | **Trainer mode**: the same personas become sparring partners for human reps, with a scorecard |

## Sources
- IndiaMART corporate blog, "1 Lakh Calls a Day": https://corporate.indiamart.com/2026/06/23/1-lakh-calls-a-day-inside-indiamarts-massive-agentic-ai-deployment/
- SquadStack case study: https://www.squadstack.ai/case-study/success-story-with-indiamart
- MediaNama, AI disclosures from Q1 FY27 call: https://www.medianama.com/2026/07/223-ai-disclosures-indiamarts-earnings-call/
- Devdiscourse / ANI coverage: https://www.devdiscourse.com/article/business/3936135-indiamart-squadstackai-deploy-indias-largest-agentic-ai-system-vani-handle-1-lakh-buyer-seller-calls-daily
- IndiaMART help, paid services: https://help.indiamart.com/knowledge-base/paid-services-of-indiamart
- IndiaMART help, Advantage Program: https://help.indiamart.com/knowledge-base/indiamart-advantage-program
