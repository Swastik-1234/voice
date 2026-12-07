"""Export saved calls to the OpenTelemetry collector (traces + metrics), e.g. to fill Grafana with history.

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 .venv/bin/python scripts/export_traces.py --days 7

Calls recorded before turn times were stored (no `at_s`) get each turn placed at the end of the matching caller
utterance in the transcript; those traces carry call.approximate=true. Metrics are stamped at export time, so
Grafana shows backfilled calls "now"; the traces keep their real times.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def with_turn_times(rec: dict) -> tuple[dict, bool]:
    ms = rec.get("metrics") or []
    if all(m.get("at_s") is not None for m in ms):
        return rec, False
    ends = [t.get("t_end") for t in rec.get("transcript") or [] if t.get("role") == "user" and t.get("t_end") is not None]
    for m, t in zip(ms, ends):
        m.setdefault("at_s", t)
    return rec, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=7)
    a = ap.parse_args()
    from app.platform import telemetry
    if not telemetry.init():
        raise SystemExit("set OTEL_EXPORTER_OTLP_ENDPOINT (e.g. http://localhost:4318)")
    since, n_calls, n_turns = time.time() - a.days * 86400, 0, 0
    for f in sorted((ROOT / "data" / "calls").glob("*.json")):
        if f.name.endswith(".score.json"):
            continue
        rec = json.loads(f.read_text())
        try:
            end = datetime.fromisoformat(rec.get("created_at", "")).timestamp()
        except ValueError:
            continue
        if end < since or len(rec.get("metrics") or []) == 0:
            continue
        rec, approx = with_turn_times(rec)
        if approx:
            rec.setdefault("providers", {})["approximate"] = "true"
        n_turns += telemetry.emit_call(rec, end - float(rec.get("duration_s") or 0))
        n_calls += 1
    telemetry.shutdown()                                  # flush before exit
    print(f"exported {n_calls} calls, {n_turns} turn spans")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
