"""Train turn detector v4 (v3 data + real IndicVoices hesitations) and compare with v3 on three test sets:
generated (v3/v4 test), REAL IndicVoices validation hesitations, REAL Gram Vaani paused-then-continued moments.
usage: python -m training.turn.train_turn_v4   ->  models/turn_detector_v4.joblib"""
import json, sys, time
import joblib, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
sys.path.insert(0, ".")
from app.pipeline.turn_model import caller_part, ctx_view, join, tail_view  # noqa: E402

load = lambda p: [json.loads(l) for l in open(p) if l.strip()]
tr = load("data/turn/v4_train.jsonl")
tf = lambda **kw: TfidfVectorizer(min_df=2, sublinear_tf=True, **kw)
feats = FeatureUnion([
    ("char", tf(analyzer="char_wb", ngram_range=(1, 5), preprocessor=caller_part)),
    ("tail", tf(analyzer="char_wb", ngram_range=(1, 5), preprocessor=tail_view)),
    ("word", tf(analyzer="word", ngram_range=(1, 2), token_pattern=r"\S+", preprocessor=caller_part)),
    ("ctx", tf(analyzer="word", ngram_range=(1, 2), token_pattern=r"\S+", preprocessor=ctx_view))])
model = make_pipeline(feats, LogisticRegression(C=4, max_iter=4000, class_weight="balanced"))
t0 = time.time(); model.fit([join(r["ctx"], r["text"]) for r in tr], [r["label"] for r in tr])
print(f"v4 trained on {len(tr)} rows in {time.time() - t0:.0f}s")
joblib.dump(model, "models/turn_detector_v4.joblib")


def report(m, rows, name):
    cls = list(m.classes_); P = m.predict_proba([join(r["ctx"], r["text"]) for r in rows])
    y = np.array([r["label"] for r in rows]); pred = np.array(cls)[P.argmax(1)]
    done = P[:, cls.index(1)] >= 0.5
    cut = float(done[y != 1].mean()) if (y != 1).any() else float("nan")
    idle = float((pred[y == 1] == 2).mean()) if (y == 1).any() else float("nan")
    rec = float(done[y == 1].mean()) if (y == 1).any() else float("nan")
    return f"{name:34s} cut-in {cut:6.1%} | done-recall {rec:6.1%} | needless hold {idle:6.1%} | n={len(rows)}"


gv = [dict(r, ctx="") for r in load("data/turn/real_pauses.jsonl") if r["kind"] != "utterance_end"]
sets = [("generated test (v4)", load("data/turn/v4_test.jsonl")), ("REAL IndicVoices validation", load("data/turn/iv_real_test.jsonl")),
        ("REAL Gram Vaani pauses (cut-in only)", gv)]
for label, path in (("v3", "models/turn_detector_v3.joblib"), ("v4", "models/turn_detector_v4.joblib")):
    m = joblib.load(path)
    print(f"--- {label}")
    for name, rows in sets:
        print("  " + report(m, rows, name))
