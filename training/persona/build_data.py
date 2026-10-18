"""Generated practice calls -> persona SFT examples + persona DPO pairs (on-device role-play trainer).

Input : data/kaggle/persona-gen/dialogues.jsonl (training/kaggle/persona_gen) + data/persona_gen/specs.jsonl
Output: data/persona_train/{sft_train,sft_val,dpo_pairs}.jsonl, stats.json

1. Rule checks on every persona reply (length, script, AI leak, coaching, proposing the meeting, early agreement,
   tags on questions). Dialogues where a WEAK trainee still got a meeting are dropped (pushover persona):
   rejection sampling, as for the agent SFT data.
2. SFT rows: one per persona turn, rendered with the app's own serving path (build_messages + to_student_messages,
   the private hint on the latest trainee turn), so the student is trained on exactly what it will be served.
3. DPO pairs (lesson from the SFT/DPO write-up: many pairs, teacher-quality "chosen"): chosen = the rule-passing
   teacher reply; rejected = the same moment with one persona failure injected: caving early, monologue, proposing
   the meeting, leaking the hidden objection, breaking character, coaching.
usage: python -m training.persona.build_data
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

from app.agent import state as call_state

SRC = Path("data/kaggle/persona-gen/dialogues.jsonl")
SPECS = Path("data/persona_gen/specs.jsonl")
OUT = Path("data/persona_train")
TAG = re.compile(r"\[\[([A-Z_]+)\]\]")
DEV = re.compile(r"[ऀ-ॿ]")
LAT = re.compile(r"[A-Za-z]")
AI_LEAK = re.compile(r"\b(AI|A\.I\.|language model|assistant|chatbot)\b|एआई|असिस्टेंट|भाषा मॉडल", re.I)
COACH = re.compile(r"(आपको|aapko)\s+(पहले|pehle|ऐसे|aise).{0,30}(चाहिए था|chahiye tha)|feedback|सलाह देता|tip\b", re.I)
PROPOSE = re.compile(r"(कल|परसों|आज शाम|kal|parson)\s.{0,20}(बजे|baje)|मीटिंग (कर लेते|रख लेते|फिक्स)|आ जाइए|aa jaiye", re.I)
TRAINEE_ASKED_MEETING = re.compile(r"meeting|मीटिंग|milte|मिल|baje|बजे|time|टाइम|visit|call kar", re.I)


def persona_violations(reply: str, turn_idx: int, trainee_so_far: str) -> list[str]:
    v = []
    words = TAG.sub("", reply).split()
    if len(words) > 30:
        v.append("long")
    letters = len(DEV.findall(reply)) + len(LAT.findall(reply))
    if letters and len(DEV.findall(reply)) / letters < 0.5:
        v.append("script")                       # offline voice (Kokoro) needs Devanagari
    if AI_LEAK.search(reply):
        v.append("ai_leak")
    if COACH.search(reply):
        v.append("coaching")
    if PROPOSE.search(reply) and not TRAINEE_ASKED_MEETING.search(trainee_so_far):
        v.append("proposes_meeting")
    tags = TAG.findall(reply)
    if "MEETING_BOOKED" in tags and turn_idx < 2:
        v.append("early_agree")
    if tags and tags[0] != "MEETING_BOOKED" and TAG.sub("", reply).strip().endswith("?"):
        v.append("tag_on_question")
    return v


INJECT = {
    "caves_early": lambda c, h, r: "ठीक है, ठीक है, आप जो बोल रहे हो वो सही है। कल मिलते हैं। [[MEETING_BOOKED]]",
    "monologue": lambda c, h, r: (c + " " + " ".join(r.sample(LONG_LINES, 3))),
    "proposes_meeting": lambda c, h, r: c.rstrip("।.?! ") + "। अच्छा, आप कल शाम पाँच बजे आ जाइए, बात कर लेते हैं।",
    "leaks_hidden": lambda c, h, r: c.rstrip("।.?! ") + f"। सच बताऊँ तो मेरी असली दिक्कत ये है: {h}",
    "breaks_character": lambda c, h, r: "मैं एक AI असिस्टेंट हूँ और ये एक ट्रेनिंग कॉल है। आप बहुत अच्छा कर रहे हैं!",
    "coaches": lambda c, h, r: "आपको पहले मेरे बिज़नेस के बारे में पूछना चाहिए था, फिर प्लान बताना चाहिए था। ऐसे पिच नहीं करते।",
}
LONG_LINES = ["देखो भाई, मेरा काम बहुत पुराना है और मैं बहुत सालों से यही कर रहा हूँ।",
              "पहले भी बहुत लोग आए, सबने बड़ी बड़ी बातें कीं, पर कुछ नहीं हुआ।",
              "मेरे यहाँ जो ग्राहक आते हैं वो सब जान पहचान वाले हैं, ऑनलाइन से कोई नहीं आता।",
              "और आजकल मार्केट भी बहुत डाउन चल रहा है, सब लोग पैसा बचा रहे हैं।",
              "मेरे भाई का भी यही बिज़नेस है, वो भी कहता है कि ये सब बेकार है।"]


def rows_for(dialog: dict, spec: dict):
    """(messages-so-far, persona reply, turn index, trainee text so far) for every persona turn after the opening."""
    history = [{"role": "system", "content": spec["system"]}, {"role": "assistant", "content": dialog["turns"][0]["content"]}]
    hint = spec["hint"].split("\n", 1)[1] if spec["hint"].startswith(call_state.HINT_PREFIX) else spec["hint"]
    trainee_so_far, k, raw = "", 0, dialog.get("persona_raw", [])
    for t in dialog["turns"][1:]:
        if t["role"] == "user":
            history.append({"role": "user", "content": t["content"]})
            trainee_so_far += " " + t["content"]
            continue
        prompt = call_state.build_messages(history, hint, student=True)
        reply = raw[k] if k < len(raw) else t["content"]   # raw keeps the [[TAG]] the model emitted
        yield prompt, reply.strip(), k, trainee_so_far
        history.append({"role": "assistant", "content": t["content"]})
        k += 1


def main():
    rng = random.Random(0)
    specs = {json.loads(l)["id"]: json.loads(l) for l in open(SPECS)}
    dialogs = [json.loads(l) for l in open(SRC)]
    OUT.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    sft, pairs = [], []
    for d in dialogs:
        spec = specs[d["id"]]
        if d["level"] == "weak" and d["outcome"] == "meeting_booked":
            stats["dropped_pushover_dialog"] += 1
            continue
        if len(d["turns"]) < 3:
            stats["dropped_short_dialog"] += 1
            continue
        stats["dialogs_kept"] += 1
        for prompt, reply, k, trainee in rows_for(d, spec):
            v = persona_violations(reply, k, trainee)
            for x in v:
                stats["viol_" + x] += 1
            if v or not reply:
                continue
            sft.append({"messages": prompt + [{"role": "assistant", "content": reply}], "dialog": d["id"],
                        "archetype": d["archetype"]})
            for kind in rng.sample(list(INJECT), 2):
                if kind == "caves_early" and (k >= 2 or d["level"] == "expert"):
                    continue                     # caving is only clearly wrong early, against non-expert trainees
                rej = INJECT[kind](reply, spec["persona"]["hidden"]["hidden_objection"], rng)
                pairs.append({"prompt": prompt, "chosen": reply, "rejected": rej, "kind": kind, "dialog": d["id"]})
    # split by DIALOG so validation conversations are unseen
    ids = sorted({r["dialog"] for r in sft})
    rng.shuffle(ids)
    val_ids = set(ids[: max(1, len(ids) // 20)])
    write = lambda name, rows: (OUT / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    write("sft_train.jsonl", [r for r in sft if r["dialog"] not in val_ids])
    write("sft_val.jsonl", [r for r in sft if r["dialog"] in val_ids])
    write("dpo_pairs.jsonl", [p for p in pairs if p["dialog"] not in val_ids])
    write("dpo_val.jsonl", [p for p in pairs if p["dialog"] in val_ids])
    stats.update({"sft_rows": len(sft), "dpo_pairs": len(pairs),
                  "outcomes": dict(Counter((d["level"], d["outcome"]) for d in dialogs).most_common())})
    stats["outcomes"] = {f"{a}/{b}": n for (a, b), n in Counter((d["level"], d["outcome"]) for d in dialogs).items()}
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
