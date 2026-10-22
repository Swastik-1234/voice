"""Trained Hinglish end-of-turn detector (training/turn/): P(caller has finished | agent's last line, transcript).

~1 ms on CPU, so it runs on every turn decision. Falls back to the hand-written rule if the model is missing.
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger("turn_model")
_MODELS = Path(__file__).resolve().parents[2] / "models"
# v3 = 3 states (DONE / MID / HOLDING, training/turn/train_turn_v3.py); v2 = DONE vs not done
# v4 = v3 + real IndicVoices hesitations; on REAL speech it beats v3 on cut-ins and needless waits (RESULTS §24)
PATH = next((p for p in (_MODELS / "turn_detector_v4.joblib", _MODELS / "turn_detector_v3.joblib",
                         _MODELS / "turn_detector.joblib") if p.exists()),
            _MODELS / "turn_detector.joblib")
SEP = " ||| "
_model = None
_loaded = False


def join(ctx: str, text: str) -> str:
    return f"{(ctx or '')[-120:]}{SEP}{text}"


def caller_part(x: str) -> str:
    return x.split(SEP, 1)[-1].lower()


def tail_view(x: str) -> str:
    """The END of the caller's words carries the signal ("…और", "500" with no unit)."""
    return " ".join(caller_part(x).split()[-2:]) + " <END>"


def ctx_view(x: str) -> str:
    """What the agent just asked: short answers to a question are complete."""
    c = x.split(SEP, 1)[0].lower()
    return " ".join(c.split()[-6:]) + (" <Q>" if "?" in c else " <NOQ>")


def p_done(ctx: str, text: str) -> float | None:
    global _model, _loaded
    if not _loaded:
        _loaded = True
        try:
            import joblib
            _model = joblib.load(PATH)
        except Exception as e:
            log.info("turn model unavailable (%s); using the rule", e)
    if _model is None or not text.strip():
        return None
    return float(_model.predict_proba([join(ctx, text)])[0][list(_model.classes_).index(1)])


def p_hold(ctx: str, text: str) -> float | None:
    """P(the caller is holding the floor: thinking, a filler, "एक मिनट"). None without a 3-state model."""
    p_done(ctx, text)                                      # loads the model
    if _model is None or 2 not in list(_model.classes_) or not text.strip():
        return None
    return float(_model.predict_proba([join(ctx, text)])[0][list(_model.classes_).index(2)])
