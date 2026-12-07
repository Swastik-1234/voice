"""Release gate: a change ships only if no measured quality got worse. One command, one verdict, a saved report.

    .venv/bin/python scripts/release_gate.py                 # tests + gold replay + simulation vs the accepted run
    .venv/bin/python scripts/release_gate.py --infra         # + the production-stack drill (docker stack must be up)
    .venv/bin/python scripts/release_gate.py --accept        # on PASS, this run becomes the new accepted baseline

Checks
  tests        the fast test suite passes
  gold         hand-labelled REAL calls (console > call > Gold label) replayed through the lead tracker: the captured
               lead vs the true lead, field by field. Deterministic and free. Must not drop below the accepted value.
  simulation   simulated buyers on a fixed seed (Groq free tier), compared with the accepted run. A rate can drop by
               at most its sampling noise (2 standard errors), so noise does not fail the gate and a real drop does.
               Hard rules regardless of the baseline: no empty agent replies, no unit question for single-unit products.
  infra        (--infra) scripts/drill_platform.py on Postgres + Redis + S3 + 2 workers: 15/15 checks.
Report: data/gate/<time>.json. Accepted baseline: data/gate/accepted.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GATE = ROOT / "data" / "gate"
PY = str(ROOT / ".venv" / "bin" / "python")
RATES = ("full_qualification_rate", "product_accuracy", "quantity_accuracy", "city_accuracy", "timeline_capture",
         "handoff_accuracy")
LOWER_IS_BETTER = ("reasks_per_call", "second_readbacks_per_call", "multi_question_turn_share")


# ------------------------------------------------------------------ gold replay (real calls, no model)
def gold_replay(calls: list[tuple[dict, dict]]) -> dict:
    """calls: (call record, gold label). Each caller turn (the corrected truth if labelled) goes through the tracker
    with the agent line that preceded it, exactly as on the live call; the final lead is compared with the label."""
    from app.agent import tracker as T
    from app.analysis.gold import FIELDS, field_ok
    right = total = 0
    per = {k: [0, 0] for k in FIELDS}
    used = 0
    for rec, label in calls:
        if rec.get("mode") != "buyer_qualification" or not label.get("slots_checked"):
            continue
        used += 1
        ctx = rec.get("context") or {}
        truth_at = {round(t.get("t", -1), 1): (t.get("truth") or t.get("asr")) for t in label.get("turns") or []}
        st, last = T.new_state(ctx), ""
        for e in rec.get("transcript") or []:
            if e.get("role") == "assistant":
                last = e.get("text", "")
            else:
                text = truth_at.get(round(e.get("t_start") or 0, 1), e.get("text", ""))
                st = T.observe(st, text, last, ctx)
        got = T.to_slots(st, {})
        for k in FIELDS:
            want = (label.get("slots") or {}).get(k)
            if want in (None, "", {}) or (k == "quantity" and (want or {}).get("value") in (None, "")):
                continue
            ok = field_ok(k, want, got.get(k))
            per[k][0] += ok
            per[k][1] += 1
            right += ok
            total += 1
    return {"calls": used, "fields": total, "entity_accuracy": round(right / total, 3) if total else None,
            "per_field": {k: f"{a}/{b}" for k, (a, b) in per.items() if b}}


def load_gold() -> list[tuple[dict, dict]]:
    out = []
    for f in sorted((ROOT / "data" / "gold").glob("*.json")):
        label = json.loads(f.read_text())
        rec = ROOT / "data" / "calls" / f"{label['call_id']}.json"
        if rec.exists():
            out.append((json.loads(rec.read_text()), label))
    return out


# ------------------------------------------------------------------ comparison
def allowed_drop(p: float, n: int) -> float:
    """Two standard errors of a rate measured on n calls (at least 5 points): the noise band of one run."""
    return max(0.05, 2 * math.sqrt(max(p * (1 - p), 0.04) / max(n, 1)))


def compare(cand: dict, base: dict | None) -> list[dict]:
    rows = []
    n = cand.get("n") or 0
    if cand.get("empty_reply_share") is not None:
        rows.append({"check": "no empty agent replies", "value": cand["empty_reply_share"], "limit": "≤ 0.02",
                     "pass": cand["empty_reply_share"] <= 0.02})
    rows.append({"check": "no unit question for single-unit products", "value": cand.get("unit_questions_single_unit"),
                 "limit": "0", "pass": not cand.get("unit_questions_single_unit")})
    if not base:
        rows.append({"check": "baseline", "value": "none yet", "limit": "run with --accept to set one", "pass": True})
        return rows
    for k in RATES:
        c, b = cand.get(k), base.get(k)
        if c is None or b is None:
            continue
        tol = allowed_drop(b, n)
        rows.append({"check": k, "value": c, "baseline": b, "limit": f"≥ {round(b - tol, 3)}", "pass": c >= b - tol})
    for k in LOWER_IS_BETTER:
        c, b = cand.get(k), base.get(k)
        if c is None or b is None:
            continue
        tol = max(0.1, abs(b) * 0.5)
        rows.append({"check": k, "value": c, "baseline": b, "limit": f"≤ {round(b + tol, 3)}", "pass": c <= b + tol})
    return rows


def sim_summary(run_dir: Path) -> dict:
    s = json.loads((run_dir / "summary.json").read_text())
    turns = empty = 0
    for line in open(run_dir / "dialogues.jsonl"):
        r = json.loads(line)
        for t in r["turns"]:
            turns += 1
            empty += not re.sub(r"\[\[[A-Z_]+\]\]", "", t["output"]).strip()
    s["empty_reply_share"] = round(empty / turns, 3) if turns else None
    return s


def run(cmd: list[str], timeout: int) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-3000:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="simulated calls (Groq free tier: keep it small)")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--infra", action="store_true")
    ap.add_argument("--accept", action="store_true")
    a = ap.parse_args()
    GATE.mkdir(parents=True, exist_ok=True)
    accepted = json.loads((GATE / "accepted.json").read_text()) if (GATE / "accepted.json").exists() else {}
    report = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": []}

    def add(name, ok, detail):
        report["checks"].append({"name": name, "pass": ok, "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)

    code, out = run([PY, "-m", "pytest", "-q", "-p", "no:warnings", "tests", "--ignore=tests/test_realtime.py"], 900)
    add("tests", code == 0, out.strip().splitlines()[-1] if out.strip() else "no output")

    g = gold_replay(load_gold())
    report["gold"] = g
    if g["entity_accuracy"] is None:
        add("gold replay", True, "no labelled buyer calls yet (label some in the console: call page > Gold label)")
    else:
        base = (accepted.get("gold") or {}).get("entity_accuracy")
        ok = base is None or g["entity_accuracy"] >= base
        add("gold replay", ok, f"lead fields right {g['entity_accuracy']:.0%} on {g['calls']} real calls "
                               f"({g['fields']} fields; accepted {base if base is not None else '—'}) {g['per_field']}")

    if not a.skip_sim:
        tag = f"gate-{time.strftime('%H%M%S')}"
        code, out = run([PY, "-m", "gym.run", "--n", str(a.n), "--seed", str(a.seed), "--concurrency", "1", "--tag", tag], 3600)
        runs = sorted((ROOT / "data" / "gym").glob(f"*-{tag}"))
        if not runs or not (runs[-1] / "summary.json").exists():
            add("simulation", False, "the simulation did not finish: " + out[-300:])
        else:
            s = sim_summary(runs[-1])
            report["simulation"] = s
            if (s.get("n") or 0) < max(5, a.n // 2):
                add("simulation", False, f"only {s.get('n')} of {a.n} simulated calls completed (API rate limits?); "
                                         f"no verdict on so few")
            else:
                rows = compare(s, accepted.get("simulation"))
                report["simulation_checks"] = rows
                bad = [r for r in rows if not r["pass"]]
                add("simulation", not bad, f"{s['n']} calls; " + ("; ".join(
                    f"{r['check']} {r['value']} (limit {r['limit']})" for r in bad) if bad else
                    f"qualified {s.get('full_qualification_rate')}, quantity {s.get('quantity_accuracy')}, "
                    f"empty replies {s.get('empty_reply_share')}"))

    if a.infra:
        code, out = run([PY, "scripts/drill_platform.py"], 900)
        add("infra drill", code == 0, next((l for l in out.splitlines()[::-1] if "checks passed" in l), out[-200:]))

    report["pass"] = all(c["pass"] for c in report["checks"])
    path = GATE / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n{'RELEASE GATE PASSED' if report['pass'] else 'RELEASE GATE FAILED'}  (report: {path.relative_to(ROOT)})")
    if report["pass"] and a.accept:
        new = {"at": report["at"], "gold": g if g["entity_accuracy"] is not None else accepted.get("gold"),
               "simulation": report.get("simulation") or accepted.get("simulation")}
        (GATE / "accepted.json").write_text(json.dumps(new, indent=2, ensure_ascii=False))
        print("accepted as the new baseline")
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
