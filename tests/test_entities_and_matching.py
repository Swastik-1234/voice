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
