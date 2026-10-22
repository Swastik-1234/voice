"""Turn-detector data v3: three states instead of two.

  1 = DONE      the caller finished; reply now
  0 = MID       cut mid-sentence; wait a little (existing v2 rows: random word-boundary cuts)
  2 = HOLDING   the caller is holding the floor: thinking ("मुझे वो... अं"), a filler/connector at the end, or an explicit
                "एक मिनट रुकिए". The agent should wait longer and, if the silence goes on, nudge gently, not answer.

Built from v2 (data/turn/{train,test}.jsonl, same dialogue split) + the lexicon in app/pipeline/hesitation.py:
* HOLDING rows: real caller turns cut at a word boundary + a hesitation/filler; cut before a connector or a
  postposition; hold requests alone or after a fragment; a bare "अं..." after the agent's question.
* DONE counter-examples, so the model never waits without a reason: complete turns that START with a filler
  ("मतलब, पांच सौ मीटर चाहिए"), complete turns + a closing ("...बस"), and short closings alone ("बस इतना ही").
usage: python -m training.turn.build_data_v3   ->  data/turn/v3_{train,test}.jsonl
"""
import json
import random
import re
from pathlib import Path

from app.pipeline import hesitation as H

random.seed(3)
D = Path("data/turn")
TRAIL = ["", "", "...", " ...", ",", "…"]
LEAD = ["", "", "हां ", "जी ", "अच्छा ", "हम्म ", "देखिए "]


def words(t):
    return t.split()


def holding_rows(ctx, t):
    w = words(re.sub(r"[.,?!।…]+", "", t))
    out = []
    if len(w) >= 2:
        k = random.randint(1, len(w) - 1)
        frag = " ".join(w[:k])
        out.append(frag + " " + random.choice(H.SOUNDS + H.FILLERS) + random.choice(TRAIL))     # "मुझे पांच सौ... अं"
        out.append(frag + random.choice(TRAIL) + " " + random.choice(H.FILLERS) + random.choice(TRAIL))
        out.append(frag + " " + random.choice(H.CONNECTORS))                                        # "...चाहिए और"
        out.append(frag + " " + random.choice(H.POSTPOSITIONS))                                     # "...इंदौर के"
        if random.random() < 0.4:
            out.append(frag + random.choice(TRAIL) + " " + random.choice(H.HOLD_REQUESTS))         # "...एक मिनट"
    # a COMPLETE answer that then continues: "पांच सौ मीटर चाहिए और..." (a whole answer outweighed the trailing
    # connector, done 0.93, when connectors only ever followed mid-sentence cuts)
    full = " ".join(w)
    if full:
        out.append(full + random.choice(["", ","]) + " " + random.choice(H.CONNECTORS[:18]) + random.choice(TRAIL))
        if random.random() < 0.5:
            out.append(full + random.choice([",", "", "..."]) + " " + random.choice(H.FILLERS[:30] + H.SOUNDS[:10])
                       + random.choice(TRAIL))
    if random.random() < 0.15:
        out.append(random.choice(LEAD) + random.choice(H.HOLD_REQUESTS) + random.choice(TRAIL))     # "हां एक मिनट रुकिए"
    if random.random() < 0.15:
        out.append(random.choice(H.SOUNDS + H.FILLERS) + random.choice(TRAIL))                      # "अं..." / "वो..."
    if random.random() < 0.10:
        out.append(random.choice(H.APPROX) + " " + random.choice(["पांच", "दो", "सौ", "500", "हज़ार", "दस"]))
    if random.random() < 0.10:
        out.append(random.choice(H.STARTERS) + random.choice(TRAIL))
    return [{"ctx": ctx, "text": x.strip(), "label": 2} for x in out if x.strip()]


def done_counterexamples(ctx, t):
    out = []
    if random.random() < 0.35:
        out.append(random.choice(H.FILLERS[:24]) + ", " + t)          # filler at the START of a finished thought
    if random.random() < 0.15:
        out.append(t.rstrip("।.?! ") + " " + random.choice(["बस", "बस इतना ही", "इतना ही", "bas", "that's it"]))
    if random.random() < 0.08:
        out.append(random.choice(H.CLOSINGS))
    return [{"ctx": ctx, "text": x.strip(), "label": 1} for x in out]


# complete turns that END in a postposition: introductions and origins ("मैं राहुल, इंडियामार्ट से"), answers to "कहाँ
# से?"; without these the model held after every "...से" (a greeting waited 2.2 s for nothing in the harness)
ORIGIN_Q = ["आप कहां से बोल रहे हैं?", "कौन बोल रहा है?", "हेलो, कौन?", "कहां से हैं आप?", "माल कहां से आएगा?", "हाँ, कौन?"]
NAMES = ["राहुल", "अमित", "प्रिया", "सुरेश", "नेहा", "विकास", "Rahul", "Amit"]
ORGS = ["इंडियामार्ट", "IndiaMART", "इंडिया मार्ट", "श्री टेक्सटाइल्स", "अग्रवाल फास्टनर्स"]
CITIES = ["दिल्ली", "सूरत", "इंदौर", "मुंबई", "राजकोट", "लुधियाना", "जयपुर", "पुणे", "Delhi", "Surat"]


COND_A = ["डिस्काउंट दो", "रेट कम करो", "सैंपल भेजो", "अच्छा लगा", "सही रेट मिला", "टाइम पर आया", "फ्री में दो",
          "पहले माल दिखाओ", "आधे दाम में दो", "कल तक भेजो", "discount do", "rate kam karo"]
COND_B = ["तो लूंगा", "तो लूंगी", "तो ले लूंगा", "तो करूंगा", "तो बताऊंगा", "तो सोचेंगे", "तो ऑर्डर दूंगा", "तो बात करेंगे",
          "तो ठीक है", "तो deal पक्की", "to lunga", "to sochenge"]


def origin_rows():
    out = []
    for _ in range(800):     # complete conditionals: "...दो तो लूंगा" (the inner "तो" made the model hold)
        out.append({"ctx": random.choice(["कोई सवाल है?", "जी, बताइए।", "प्लान 2,999 रुपये महीने का है।", ""]),
                    "text": (random.choice(["", "अगर ", "हां "]) + random.choice(["पचास परसेंट ", "थोड़ा ", ""]) +
                             random.choice(COND_A) + " " + random.choice(COND_B) + random.choice(["", "।"])).strip(),
                    "label": 1})
    for _ in range(1500):
        form = random.random()
        if form < 0.45:
            t = random.choice(["नमस्ते सर, ", "हेलो सर, ", "नमस्ते जी, ", "जी, ", "हाँ जी, ", "सर, ", ""]) + \
                random.choice(["मैं " + random.choice(NAMES) + ", ", "मैं ", ""]) + random.choice(ORGS) + " से" + \
                random.choice(["", ".", " बोल रहा हूँ", " बोल रही हूँ", " हूँ"])
        else:
            t = random.choice(["", "जी, ", "हाँ, ", "मैं "]) + random.choice(CITIES) + " से" + random.choice(["", ".", " हूँ"])
        out.append({"ctx": random.choice(ORIGIN_Q + ["जी, बताइए।", ""]), "text": t.strip(), "label": 1})
    return out


def main():
    for split in ("train", "test"):
        rows = [json.loads(l) for l in open(D / f"{split}.jsonl")]
        done = [r for r in rows if r["label"] == 1]
        aug = []
        for r in done:
            aug += holding_rows(r["ctx"], r["text"])
            aug += done_counterexamples(r["ctx"], r["text"])
        out = rows + aug + (origin_rows() if split == "train" else origin_rows()[:300])
        random.shuffle(out)
        (D / f"v3_{split}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out))
        c = [sum(x["label"] == k for x in out) for k in (0, 1, 2)]
        print(f"{split}: {len(out)} rows | mid {c[0]}  done {c[1]}  holding {c[2]}")


if __name__ == "__main__":
    main()
