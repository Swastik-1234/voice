"""Gold set: real calls with hand-checked truth, the yardstick for speech recognition and lead capture.

A label (blob gold/<call_id>.json, never committed: it holds what callers said) is:
  {"call_id", "channel", "labelled_at",
   "turns": [{"t": 12.4, "asr": "what the live STT heard", "truth": "what the caller really said"}],
   "slots": {"product": "...", "quantity": {"value": 35, "unit": "piece"}, "city": "...", "timeline": "..."},
   "notes": "..."}
A truth field may list accepted spellings separated by "|" ("दिल्ली|Delhi"). Empty truth = not labelled.

From labels: word and character error rate of the live STT on real calls (per channel: phone audio is the hard
case), and entity accuracy = lead fields the agent got right / lead fields labelled.
"""
from __future__ import annotations

import time
import unicodedata

FIELDS = ("product", "quantity", "city", "timeline")


def norm(text: str) -> str:
    """Casefold, punctuation (incl. the danda) to spaces. Devanagari vowel signs are marks, not punctuation: kept."""
    t = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in str(text or "").casefold())
    return " ".join(t.split())


def edits(a: list, b: list) -> int:
    """Levenshtein distance between two token lists."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def template(rec: dict, card: dict | None = None) -> dict:
    """A label to fill in: the live transcript as the starting truth and the agent's final lead as the starting slots,
    so labelling is correcting, not typing from scratch."""
    turns = [{"t": round(e.get("t_start") or 0, 2), "asr": e.get("text", ""), "truth": ""}
             for e in rec.get("transcript") or [] if e.get("role") == "user"]
    got = (card or {}).get("slots") or {}
    slots = {k: got.get(k) for k in FIELDS}
    return {"call_id": rec.get("call_id"), "channel": "phone" if rec.get("source") == "phone" else "web",
            "turns": turns, "slots": slots, "slots_checked": False, "notes": "", "labelled_at": None}


def stamp(label: dict) -> dict:
    label["labelled_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return label


def _options(v) -> list[str]:
    return [norm(x) for x in str(v).split("|") if norm(x)]


def field_ok(name: str, truth, got) -> bool:
    if name == "quantity":
        t, g = truth or {}, got or {}
        try:
            same_value = float(t.get("value")) == float(g.get("value"))
        except (TypeError, ValueError):
            return False
        tu, gu = norm(t.get("unit")), norm(g.get("unit"))
        return same_value and (not tu or tu == gu or tu in _options(gu))
    opts, g = _options(truth), norm(got if not isinstance(got, dict) else got.get("value", ""))
    return bool(g) and any(o == g or (len(o) > 3 and (o in g or g in o)) for o in opts)


def score(label: dict, card: dict | None) -> dict:
    """One labelled call: STT errors on the turns with a truth, and lead fields right/wrong."""
    w_err = w_n = c_err = c_n = 0
    for t in label.get("turns") or []:
        truth = norm(t.get("truth"))
        if not truth:
            continue
        hyp = norm(t.get("asr"))
        w_err += edits(hyp.split(), truth.split())
        w_n += len(truth.split())
        c_err += edits(list(hyp.replace(" ", "")), list(truth.replace(" ", "")))
        c_n += len(truth.replace(" ", ""))
    got = (card or {}).get("slots") or {}
    fields = {}
    if label.get("slots_checked"):
        for k in FIELDS:
            truth = (label.get("slots") or {}).get(k)
            if truth in (None, "", {}) or (k == "quantity" and (truth or {}).get("value") in (None, "")):
                continue
            fields[k] = field_ok(k, truth, got.get(k))
    return {"call_id": label.get("call_id"), "channel": label.get("channel"), "word_errors": w_err, "words": w_n,
            "char_errors": c_err, "chars": c_n, "fields": fields}


def summarize(scored: list[dict]) -> dict:
    words = sum(s["words"] for s in scored)
    chars = sum(s["chars"] for s in scored)
    f = [(k, ok) for s in scored for k, ok in s["fields"].items()]
    per = {k: {"right": sum(ok for kk, ok in f if kk == k), "n": sum(kk == k for kk, _ in f)} for k in FIELDS}
    return {"calls": len(scored), "words": words,
            "wer": round(sum(s["word_errors"] for s in scored) / words, 3) if words else None,
            "cer": round(sum(s["char_errors"] for s in scored) / chars, 3) if chars else None,
            "entity_accuracy": round(sum(ok for _, ok in f) / len(f), 3) if f else None,
            "entity_fields": len(f), "per_field": per}
