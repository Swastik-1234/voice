"""Build end-of-turn training data: "has the caller finished?" for Hinglish phone turns, GIVEN the agent's last line.

Context matters most for short answers: "बीस मीटर" after "कितने मीटर चाहिए?" is finished; the same words
mid-sentence are not. Without context a model learns "short = unfinished", which is exactly wrong on a phone call.

Sources: simulated caller turns (gym) and real caller turns (data/calls) with the preceding agent line; synthetic
Hinglish utterances (data/asr) with an agent question matching the entity they answer.
complete   = a whole caller turn (punctuation randomly stripped: live interim text often has none)
incomplete = the same turn cut at a word boundary, unless that cut is itself a complete turn in the data.
Split by source dialogue.
"""
import glob, json, random, re
from pathlib import Path

random.seed(0)
OUT = Path("data/turn"); OUT.mkdir(parents=True, exist_ok=True)
PUNCT = re.compile(r"[.,?!।…]+")
QUESTIONS = {"quantity": ["कितनी क्वांटिटी चाहिए?", "कितने पीस या मीटर चाहिए?", "Kitni quantity chahiye?"],
             "city": ["डिलीवरी किस शहर में चाहिए?", "Delivery kis city mein chahiye?"],
             "product": ["आपको कौन सा प्रोडक्ट चाहिए?", "Aapko kya chahiye?"],
             None: ["जी, बताइए।", "और कुछ?", ""]}


def norm(t):
    return re.sub(r"\s+", " ", t or "").strip()


groups = []          # (group_id, [(ctx, caller_turn)])
for l in open("data/asr/utterances_train.jsonl"):
    r = json.loads(l)
    e = r["entities"]
    key = "quantity" if e.get("quantity") else "city" if e.get("city") else "product" if e.get("product") else None
    groups.append((r["id"], [(random.choice(QUESTIONS[key]), t) for t in (r["spoken"], r["label"])]))
for f in glob.glob("data/gym/*/dialogues.jsonl"):
    for i, l in enumerate(open(f)):
        r, ctx, pairs = json.loads(l), "", []
        for m in r["dialogue"]:
            role, txt = (m[0], m[1]) if isinstance(m, list) else (m.get("role"), m.get("content"))
            if role == "caller" and txt:
                pairs.append((ctx, txt))
            elif txt:
                ctx = txt
        groups.append((f"{f}:{i}", pairs))
for f in glob.glob("data/calls/*.json"):
    if f.endswith(".score.json"):
        continue
    ctx, pairs = "", []
    for t in json.load(open(f)).get("transcript", []):
        if t["role"] == "user" and t["text"]:
            pairs.append((ctx, t["text"]))
        elif t["text"]:
            ctx = t["text"]
    groups.append((f, pairs))

# Real callers answer in 1-3 words ("हां", "बीस मीटर", "Indore"); simulated buyers rarely do. Without these, the
# model learns "short = unfinished" and would make the agent wait on exactly the answers callers complained about.
YES = ["हां", "हाँ", "हां जी", "जी", "जी हां", "हां सही है", "सही है", "बिल्कुल", "ठीक है", "हां बोलिए", "haan", "haan ji", "ji",
       "sahi hai", "ok", "yes", "हां कर सकते हैं", "नहीं", "नहीं जी", "nahi", "अभी नहीं"]
NUMS = ["दो", "पांच", "दस", "बीस", "पचास", "सौ", "पांच सौ", "हज़ार", "ढाई हज़ार", "दो हज़ार", "20", "50", "100", "500", "1000",
        "2500", "do", "bees", "paanch sau", "dhai hazaar"]
UNITS = ["मीटर", "पीस", "किलो", "टन", "meter", "piece", "kg", "ton", "बॉक्स", "dozen"]
CITY_ANS = ["Indore", "इंदौर", "Surat", "सूरत", "Pune", "पुणे", "Delhi", "दिल्ली", "Ludhiana", "लुधियाना", "Mumbai", "मुंबई",
            "Jaipur", "जयपुर", "इंदौर में", "Surat mein", "Indore hi"]
TIME_ANS = ["अगले हफ्ते", "अगले हफ्ते तक", "दो दिन में", "जल्दी", "इसी महीने", "next week", "kal tak", "तुरंत"]
SPEC_ANS = ["Scheduled", "Unscheduled", "चार इंच", "4 inch", "20 mm", "ISI वाला", "मेश वाली", "resale", "अपनी factory के लिए",
            "Resale के लिए", "खुद के use के लिए"]
Q = {"yes": ["दो मिनट बात कर सकते हैं?", "क्या ये सही है?", "तो 20 मीटर, सही है?", "आपको पीवीसी पाइप ही चाहिए ना?",
             "Kya abhi baat kar sakte hain?", "व्हाट्सऐप पर भेज दूँ?"],
     "qty": ["कितनी क्वांटिटी चाहिए?", "कितने पीस या मीटर चाहिए?", "कितने मीटर चाहिए आपको?", "Kitni quantity chahiye?"],
     "unit": ["20 क्या है? किलो, पीस या मीटर?", "पीस में या मीटर में?"],
     "city": ["डिलीवरी किस शहर में चाहिए?", "डिलीवरी इंदौर में ही चाहिए ना?", "Delivery kis city mein?"],
     "time": ["कब तक चाहिए?", "कोई टाइमलाइन है?"],
     "spec": ["शेड्यूल्ड या अनशेड्यूल्ड?", "किस साइज़ का चाहिए?", "अपने इस्तेमाल के लिए या resale के लिए?"]}
short = []
for _ in range(1500):
    kind = random.choice(list(Q))
    a = {"yes": lambda: random.choice(YES),
         "qty": lambda: f"{random.choice(NUMS)} {random.choice(UNITS)}",
         "unit": lambda: random.choice(UNITS),
         "city": lambda: random.choice(CITY_ANS),
         "time": lambda: random.choice(TIME_ANS),
         "spec": lambda: random.choice(SPEC_ANS)}[kind]()
    if kind == "qty" and random.random() < 0.3:
        a = f"{random.choice(YES[:6])}, {a}"
    short.append((random.choice(Q[kind]), a + random.choice(["", ".", "?", ","][:3])))
for i in range(0, len(short), 5):
    groups.append((f"short-{i}", short[i:i + 5]))

# Colloquial Hinglish customer turns (ankitdhiman/colloquial-hinglish-conversations, BFSI calls; licence not stated, so
# prototype use only): real-style fillers, restarts and code-switching that simulated buyers rarely produce.
EXT = Path("data/external/colloquial_hinglish.jsonl")
GENERIC_Q = ["जी, बताइए?", "कोई सवाल है आपका?", "क्या आप अभी बात कर सकते हैं?", "आपको किस चीज़ की ज़रूरत है?", ""]
if EXT.exists():
    for i, l in enumerate(open(EXT)):
        m = json.loads(l)
        groups.append((f"ext-{i}", [(random.choice(GENERIC_Q), m[0]["content"])]))

complete_set = {PUNCT.sub("", norm(t)).lower() for _, ps in groups for _, t in ps}
random.shuffle(groups)
split = int(len(groups) * 0.85)
for name, part in (("train", groups[:split]), ("test", groups[split:])):
    rows = []
    for _, ps in part:
        for ctx, t in ps:
            t, ctx = norm(t), norm(ctx)[-120:]
            words = t.split()
            if not words:
                continue
            rows.append({"ctx": ctx, "text": t if random.random() < 0.5 else PUNCT.sub("", t).strip(), "label": 1})
            if len(words) >= 2:
                for k in random.sample(range(1, len(words)), min(2, len(words) - 1)):
                    p = PUNCT.sub("", " ".join(words[:k])).strip()
                    if p and p.lower() not in complete_set:
                        rows.append({"ctx": ctx, "text": p, "label": 0})
    random.shuffle(rows)
    (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print(name, len(rows), "complete", sum(r["label"] for r in rows))
