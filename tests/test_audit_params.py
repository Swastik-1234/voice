"""The batch auditor hears the call the way the live STT does (calls 20261207-164447 / 165551 / 163749 came back in
Telugu script with language=multi, and Dec 3 phone calls came back empty)."""
from app.analysis.audit import _audit_params
from app.config import settings


def test_auditor_uses_the_live_stt_language_numerals_and_safe_keyterms():
    p = _audit_params({"context": {"buyer_name": "Anita ji", "city": "Ludhiana", "searched": "PVC Pipe"}})
    d = dict(p)
    assert d["language"] == settings.deepgram_language != "multi"
    assert d["smart_format"] == "false" and d["numerals"] == "true"
    terms = [v for k, v in p if k == "keyterm"]
    assert "Ludhiana" in terms and "Anita" in terms and 0 < len(terms) <= 50
    assert not any("pipe" in t.lower() for t in terms)          # boosting "Pipe" turned "पीस" into "Pipe"
