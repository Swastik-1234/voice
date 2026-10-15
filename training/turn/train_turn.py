"""Train the Hinglish end-of-turn model and compare it with the hand-written rule (app/pipeline/turn.py).

Features: caller words (char + word n-grams), the last two words (where "…और" / "500" live), and the agent's last
line (a question makes short answers complete) -> logistic regression. ~1 ms on CPU.
Saved to models/turn_detector.joblib.
"""
import json, sys, time
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline

sys.path.insert(0, ".")
from app.pipeline.turn import is_probably_incomplete
from app.pipeline.turn_model import caller_part, ctx_view, join, tail_view

load = lambda n: [json.loads(l) for l in open(f"data/turn/{n}.jsonl")]
tr, te = load("train"), load("test")
X, y = [join(r["ctx"], r["text"]) for r in tr], np.array([r["label"] for r in tr])
Xt, yt = [join(r["ctx"], r["text"]) for r in te], np.array([r["label"] for r in te])

tf = lambda **kw: TfidfVectorizer(min_df=2, sublinear_tf=True, **kw)
feats = FeatureUnion([
    ("char", tf(analyzer="char_wb", ngram_range=(1, 5), preprocessor=caller_part)),
    ("tail", tf(analyzer="char_wb", ngram_range=(1, 5), preprocessor=tail_view)),
    ("word", tf(analyzer="word", ngram_range=(1, 2), token_pattern=r"\S+", preprocessor=caller_part)),
    ("ctx", tf(analyzer="word", ngram_range=(1, 2), token_pattern=r"\S+", preprocessor=ctx_view)),
])
model = make_pipeline(feats, LogisticRegression(C=4, max_iter=3000, class_weight="balanced"))
model.fit(X, y)

p = model.predict_proba(Xt)[:, 1]
rule = np.array([0 if is_probably_incomplete(r["text"]) else 1 for r in te])
print(f"rule  : acc={accuracy_score(yt, rule):.3f}  f1(complete)={f1_score(yt, rule):.3f}  "
      f"false 'done' on unfinished={np.mean(rule[yt == 0] == 1):.3f}")
pred = (p >= 0.5).astype(int)
print(f"model : acc={accuracy_score(yt, pred):.3f}  f1(complete)={f1_score(yt, pred):.3f}  "
      f"false 'done' on unfinished={np.mean(pred[yt == 0] == 1):.3f}")
short = np.array([len(r["text"].split()) <= 2 for r in te])
print(f"  short complete answers (<=2 words) scored done: {np.mean(pred[(yt == 1) & short]):.2f} "
      f"(n={int(((yt == 1) & short).sum())})")
for th in (0.8, 0.9):
    sure = p >= th
    print(f"  p>={th}: covers {np.mean(sure[yt == 1]):.2f} of complete turns, wrong on {np.mean(sure[yt == 0]):.3f} of unfinished")
t0 = time.perf_counter(); [model.predict_proba([x]) for x in Xt[:200]]
print(f"latency {1000 * (time.perf_counter() - t0) / 200:.2f} ms/utterance")
joblib.dump(model, "models/turn_detector.joblib")
cases = [("दो मिनट बात कर सकते हैं?", "हां"), ("कितने मीटर चाहिए आपको?", "बीस मीटर"), ("कितने मीटर चाहिए आपको?", "मुझे 500"),
         ("डिलीवरी किस शहर में करनी है?", "Indore"), ("कितने पीस या मीटर चाहिए?", "दो piece"), ("जी, बताइए।", "rate kya hai aur"),
         ("शेड्यूल्ड या अनशेड्यूल्ड?", "Scheduled"), ("कब तक चाहिए?", "अगले हफ्ते तक"), ("जी, बताइए।", "तो"),
         ("कितनी क्वांटिटी चाहिए?", "और delivery"), ("ये सही है?", "सही है")]
for c, s in cases:
    print(f"  {c[:28]!r:32} {s!r:22} p_done={model.predict_proba([join(c, s)])[0, 1]:.2f}  rule={'done' if not is_probably_incomplete(s) else 'wait'}")
