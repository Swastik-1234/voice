"""The release gate's own logic: gold replay through the tracker, and noise-aware comparison with the baseline."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("release_gate", Path(__file__).parents[1] / "scripts" / "release_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def _call():
    rec = {"call_id": "c1", "mode": "buyer_qualification",
           "context": {"city": "Ludhiana", "searched": "Industrial Sewing Machine", "buyer_name": "Anita ji"},
           "transcript": [{"role": "assistant", "text": "नमस्ते, सिलाई मशीन की इन्क्वायरी की थी, बात कर सकते हैं?", "t_start": 0},
                          {"role": "user", "text": "हाँ जी", "t_start": 3.0},
                          {"role": "assistant", "text": "कितनी मशीनें चाहिए?", "t_start": 5},
                          {"role": "user", "text": "35, 35 तीस", "t_start": 8.0},     # live STT garbled it
                          {"role": "assistant", "text": "35 पीस, सही है?", "t_start": 10},
                          {"role": "user", "text": "हाँ", "t_start": 12.0}]}
    label = {"call_id": "c1", "slots_checked": True,
             "turns": [{"t": 3.0, "asr": "हाँ जी", "truth": "हाँ जी"}, {"t": 8.0, "asr": "35, 35 तीस", "truth": "35 मशीनें"},
                       {"t": 12.0, "asr": "हाँ", "truth": "हाँ"}],
             "slots": {"product": "Industrial Sewing Machine|सिलाई मशीन", "quantity": {"value": 35, "unit": "piece"},
                       "city": "Ludhiana", "timeline": ""}}
    return rec, label


def test_gold_replay_scores_the_tracker_on_the_true_words():
    g = gate.gold_replay([_call()])
    # the garbled "35, 35 तीस" is replayed as the true "35 मशीनें" -> 35 piece; the city was never asked on this call,
    # so the lead really lacks it (the enquiry's city alone is not a confirmed lead field)
    assert g["calls"] == 1 and g["per_field"] == {"product": "1/1", "quantity": "1/1", "city": "0/1"}
    assert g["entity_accuracy"] == 0.667
    rec, label = _call()
    label["slots"]["quantity"] = {"value": 50, "unit": "piece"}                  # the tracker would be wrong
    assert gate.gold_replay([(rec, label)])["per_field"]["quantity"] == "0/1"
    label["slots_checked"] = False
    assert gate.gold_replay([(rec, label)])["calls"] == 0                         # unchecked labels are not used


def test_comparison_tolerates_noise_but_not_real_drops():
    base = {"n": 12, "full_qualification_rate": 0.5, "quantity_accuracy": 0.8, "reasks_per_call": 0.1}
    same = {"n": 12, "full_qualification_rate": 0.42, "quantity_accuracy": 0.75, "reasks_per_call": 0.15,
            "empty_reply_share": 0.0, "unit_questions_single_unit": 0}
    assert all(r["pass"] for r in gate.compare(same, base))                       # within one run's noise
    worse = {**same, "full_qualification_rate": 0.1}
    assert not next(r for r in gate.compare(worse, base) if r["check"] == "full_qualification_rate")["pass"]
    silent = {**same, "empty_reply_share": 0.2}
    assert not next(r for r in gate.compare(silent, base) if "empty" in r["check"])["pass"]
    unit = {**same, "unit_questions_single_unit": 1}
    assert not next(r for r in gate.compare(unit, None) if "unit" in r["check"])["pass"]
