"""Train the 3-state Hinglish turn detector (DONE / MID / HOLDING) and report the errors a caller actually feels.

Features as v2 (caller char + word n-grams, the last two words, the agent's last line), multinomial logistic
regression, ~1 ms on CPU. The two costly mistakes are reported separately:
  cut-in    : the caller was mid-thought (MID or HOLDING) and the model said DONE -> the agent talks over them
  idle wait : the caller was DONE and the model said HOLDING -> the agent waits seconds for nothing
usage: python -m training.turn.train_turn_v3   ->  models/turn_detector_v3.joblib
"""
import json
import sys
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

sys.path.insert(0, ".")
from app.pipeline.turn_model import caller_part, ctx_view, join, tail_view  # noqa: E402

load = lambda n: [json.loads(l) for l in open(f"data/turn/{n}.jsonl")]
tr, te = load("v3_train"), load("v3_test")
X, y = [join(r["ctx"], r["text"]) for r in tr], np.array([r["label"] for r in tr])
Xt, yt = [join(r["ctx"], r["text"]) for r in te], np.array([r["label"] for r in te])

tf = lambda **kw: TfidfVectorizer(min_df=2, sublinear_tf=True, **kw)
feats = FeatureUnion([
    ("char", tf(analyzer="char_wb", ngram_range=(1, 5), preprocessor=caller_part)),
    ("tail", tf(analyzer="char_wb", ngram_range=(1, 5), preprocessor=tail_view)),
    ("word", tf(analyzer="word", ngram_range=(1, 2), token_pattern=r"\S+", preprocessor=caller_part)),
    ("ctx", tf(analyzer="word", ngram_range=(1, 2), token_pattern=r"\S+", preprocessor=ctx_view)),
])
model = make_pipeline(feats, LogisticRegression(C=4, max_iter=4000, class_weight="balanced"))
t0 = time.time()
model.fit(X, y)
print(f"trained on {len(X)} rows in {time.time() - t0:.0f}s")

P = model.predict_proba(Xt)
cls = list(model.classes_)
pred = np.array(cls)[P.argmax(1)]
names = {0: "MID", 1: "DONE", 2: "HOLDING"}
print("accuracy", round(float((pred == yt).mean()), 3))
for k in (0, 1, 2):
    m = yt == k
    print(f"  {names[k]:8s} recall {float((pred[m] == k).mean()):.3f}  (n={int(m.sum())})")
cut_in = float((pred[yt != 1] == 1).mean())
idle = float((pred[yt == 1] == 2).mean())
print(f"cut-in (mid-thought scored DONE): {cut_in:.3f} | idle wait (DONE scored HOLDING): {idle:.3f}")

# the old binary model on the same test set, for the comparison that matters (cut-ins on holding fragments)
try:
    old = joblib.load("models/turn_detector.joblib")
    po = old.predict_proba(Xt)[:, list(old.classes_).index(1)]
    print(f"v2 model on this test set: cut-in on HOLDING rows {float((po[yt == 2] >= 0.5).mean()):.3f}, "
          f"on MID rows {float((po[yt == 0] >= 0.5).mean()):.3f}, DONE recall {float((po[yt == 1] >= 0.5).mean()):.3f}")
except Exception as e:
    print("v2 comparison skipped:", e)

t0 = time.perf_counter()
[model.predict_proba([x]) for x in Xt[:200]]
print(f"latency {1000 * (time.perf_counter() - t0) / 200:.2f} ms/utterance")
joblib.dump(model, "models/turn_detector_v3.joblib")

probe = [("कितने मीटर चाहिए आपको?", "बीस मीटर"), ("दो मिनट बात कर सकते हैं?", "हां"), ("कितने मीटर चाहिए आपको?", "मुझे वो... अं"),
         ("जी, बताइए।", "मतलब, पांच सौ मीटर चाहिए"), ("जी, बताइए।", "देखिए बात ये है कि"), ("कब तक चाहिए?", "एक मिनट रुकिए"),
         ("कितने पीस चाहिए?", "करीब पांच"), ("और कुछ?", "बस इतना ही"), ("डिलीवरी किस शहर में?", "इंदौर के"),
         ("जी, बताइए।", "हमारी फैक्ट्री में वो क्या है ना"), ("ये सही है?", "हां सही है"), ("जी, बताइए।", "सोच रहा हूँ"),
         ("कितनी क्वांटिटी चाहिए?", "पांच सौ मीटर, और"), ("जी, बताइए।", "अच्छा ठीक है")]
for c, s in probe:
    p = model.predict_proba([join(c, s)])[0]
    print(f"  {s!r:34} -> {names[cls[int(p.argmax())]]:8s} done {p[cls.index(1)]:.2f} hold {p[cls.index(2)]:.2f}")
