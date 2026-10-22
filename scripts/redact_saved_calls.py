"""Re-run PII redaction over every saved call record and scorecard (after the redaction rules improve).
usage: python scripts/redact_saved_calls.py      (rewrites data/calls/*.json in place; audio is not touched)"""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from app.analysis.compliance import redact, redact_record  # noqa: E402
from app.config import settings  # noqa: E402


def scrub(x):
    if isinstance(x, str):
        return redact(x)[0]
    if isinstance(x, list):
        return [scrub(v) for v in x]
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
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
