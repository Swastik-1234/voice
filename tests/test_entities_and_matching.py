from app.agent.entities import extract_quantities
from app.agent.knowledge import match_city, search_catalog


def q(text):
    return [(x["value"], x["unit"]) for x in extract_quantities(text)]


def test_hindi_number_words_and_units():
    assert q("ढाई हज़ार मीटर चाहिए") == [(2500.0, "meter")]
    assert q("साढ़े सात सौ किलो") == [(750.0, "kg")]
    assert q("बीस मीटर") == [(20.0, "meter")]
    assert q("3000 टन") == [(3000.0, "tonne")]


def test_precomposed_nukta_is_normalised():
    # U+095B (precomposed ज़) once made "पंद्रह हज़ार" parse as 15
    assert q("पंद्रह हज़ार पीस")[0][0] == 15000.0


def test_city_skeleton_match():
    assert match_city("Indoor.")[0] == "Indore"
    assert match_city("इंदोर में")[0] == "Indore"
    assert match_city("Dehai haza meter") is None          # garbled ढाई, not Delhi
    assert match_city("aapne apne plan ke baare mein") is None   # 'apne' is not Pune


def test_catalogue_mixed_script():
    assert search_catalog("PVC पाइप")[0]["name"] == "PVC Pipe"
    assert search_catalog("कपैसिटर चाहिए")[0]["name"] == "Capacitor"


def test_phone_numbers_spoken_digit_by_digit_are_redacted():
    from app.analysis.compliance import redact, redact_record
    assert redact("Number है 7 7 3 5 1 6 4 4 2 1.")[0] == "Number है [PHONE]."
    assert "[PHONE]" in redact("सुनिए, मैंने 773‑516‑442‑1 नोट किया है")[0]          # U+2011 hyphens
    assert redact("2,500 मीटर, 30 पीस, कल 5 बजे")[1] == []                         # quantities untouched
    rec = {"transcript": [{"role": "user", "text": "7 7 3 5 1"}, {"role": "assistant", "text": "जी,"},
                          {"role": "user", "text": "6 double 4 2 1."}], "events": []}
    redact_record(rec)
    assert "7" not in rec["transcript"][0]["text"] and "double" not in rec["transcript"][2]["text"]


def test_repeated_or_corrected_numbers_are_separate_mentions():
    # live phone call 20261203-172225: the caller said "35, 35. तीस." and the parser summed it to 100, so the
    # grounding guard refused the agent's correct "35 पीस" and asked for the quantity again after a clear "yes"
    from app.agent.entities import extract_quantities
    vals = lambda t: [q["value"] for q in extract_quantities(t)]
    assert vals("35, 35. तीस.") == [35, 35, 30]
    assert vals("35 35") == [35, 35] and vals("बीस पच्चीस पीस") == [20, 25]
    assert vals("twenty five pieces") == [25] and vals("दो सौ पचास किलो") == [250] and vals("एक हज़ार पांच सौ") == [1500]
    assert vals("2,500 meter") == [2500] and vals("2.5 ton") == [2.5] and vals("साढ़े तीन सौ मीटर") == [350]
