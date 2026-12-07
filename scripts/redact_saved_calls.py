"""Re-run PII redaction over every saved call record and scorecard (after the redaction rules improve).
usage: python scripts/redact_saved_calls.py      (rewrites data/calls/*.json in place; audio is not touched)"""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from app.analysis.compliance import redact, redact_record  # noqa: E402
from app.config import settings  # noqa: E402


# identifiers, not speech: "20261013-121916-e00c1d" looks like a dashed phone number to the redactor, and a run of
# this script once rewrote 155 call ids and audio paths to "[PHONE]-e00c1d" (the library and analytics then failed)
KEEP = {"call_id", "audio", "created_at", "mode", "source", "ai_role", "auditor", "evaluator", "verdict", "kind"}


def scrub(x, key=None):
    if key in KEEP:
        return x
    if isinstance(x, str):
        return redact(x)[0]
    if isinstance(x, list):
        return [scrub(v) for v in x]
    if isinstance(x, dict):
        return {k: scrub(v, k) for k, v in x.items()}
    return x


changed = 0
for p in sorted(Path(settings.calls_dir).glob("*.json")):
    before = p.read_text()
    d = json.loads(before)
    d = scrub(d) if p.name.endswith(".score.json") else scrub(redact_record(d))
    after = json.dumps(d, ensure_ascii=False, indent=2)
    if after != before:
        p.write_text(after)
        changed += 1
print(f"rewrote {changed} files")
