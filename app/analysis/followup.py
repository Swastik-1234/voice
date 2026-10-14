"""Omnichannel follow-up: after a call, draft the WhatsApp message that confirms what was agreed, so the buyer or
seller never has to repeat themselves (the same context carries from voice to chat).
Drafted deterministically from the structured call state, so it can't hallucinate. Shown in the UI; sending
needs a WhatsApp Business API account and is out of scope for the demo.
"""
from __future__ import annotations


def _qty(q) -> str:
    if isinstance(q, dict) and q.get("value") is not None:
        v = q["value"]
        v = int(v) if float(v).is_integer() else v
        return f"{v:,} {q.get('unit') or ''}".strip()
    return ""


def draft(rec: dict) -> dict | None:
    s, c, mode = rec.get("slots") or {}, rec.get("context") or {}, rec.get("mode")
    if mode == "buyer_qualification":
        name = c.get("buyer_name", "ji")
        specs = ", ".join(f"{v}" for v in (s.get("specs") or {}).values() if v)
        parts = [p for p in [s.get("product"), specs, _qty(s.get("quantity"))] if p]
        lines = [f"Namaste {name} 🙏 IndiaMART se Asha.", "Aapki requirement humne note kar li hai:",
                 f"• {' · '.join(parts) or 'details pending'}"]
        if s.get("city"):
            lines.append(f"• Delivery: {s['city']}" + (f", {s['timeline']}" if s.get("timeline") else ""))
        lines += ["Verified suppliers jald hi aapko contact karenge.", "Kuch badalna ho toh isi message par reply karein."]
        ready = bool(s.get("product") and s.get("quantity") and s.get("city"))
        return {"channel": "whatsapp", "to": name, "text": "\n".join(lines), "ready_to_send": ready}
    if mode == "seller_pitch":
        name = c.get("seller_name", "ji")
        pkg = s.get("recommended_package") or "IndiaMART paid plan"
        nxt = s.get("next_step") or "humari team aapse sampark karegi"
        text = (f"Namaste {name} 🙏 IndiaMART se Asha.\nJaisa baat hui, {pkg} ki details aur benefits yeh rahe.\n"
                f"Next step: {nxt}.\nKoi sawal ho toh isi number par reply karein.")
        return {"channel": "whatsapp", "to": name, "text": text, "ready_to_send": bool(s.get("recommended_package"))}
    return None
