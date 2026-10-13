"""Build the SFT dataset from gym runs (teacher = the production talker, e.g. Sarvam 105B).

Selection = "rejection sampling" on two levels:
  dialogue level: the call actually succeeded against ground truth (full qualification, or a correct
                  handoff when the caller demanded a human) AND the judge scored it >= --min-judge
  turn level:     the teacher's turn passes every deterministic rule in training/rules.py
The student therefore imitates only behaviour that was verified to work.

    python -m training.export_sft data/gym/*sarvam* --out data/train
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from collections import Counter
from pathlib import Path

from app.agent.state import to_student_messages
from training.rules import check_turn

def dialogue_ok(r: dict, min_judge: int) -> bool:
    e = r["eval"]
    success = e["full_qualification"] or (e["handoff_expected"] and e["handoff_done"])
    j = r.get("judge", {}).get("overall")
    return success and e["handoff_correct"] and (j is None or j >= min_judge)


def main(paths: list[str], out: Path, min_judge: int, val_frac: float, seed: int):
    files = [f for p in paths for f in glob.glob(str(Path(p) / "dialogues.jsonl")) or glob.glob(p)]
    dialogues = [json.loads(l) for f in files for l in open(f)]
    rng = random.Random(seed)
    kept_d, examples, viol = 0, [], Counter()
    for r in dialogues:
        if not dialogue_ok(r, min_judge):
            continue
        kept_d += 1
        for i, t in enumerate(r["turns"]):
            hints = next((m["content"] for m in reversed(t["input"]) if m["role"] == "system" and "CALL STATE" in m["content"]), "")
            v = check_turn(t["output"], hints, turn_index=i + 1)
            viol.update(v)
            if v:
                continue
            examples.append({"scenario": r["scenario"]["id"], "turn": i,
                             "messages": to_student_messages(t["input"]) + [{"role": "assistant", "content": t["output"]}]})
    # split by DIALOGUE so validation scenarios are unseen
    ids = sorted({e["scenario"] for e in examples})
    rng.shuffle(ids)
    val_ids = set(ids[: max(1, int(len(ids) * val_frac))])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sft_train.jsonl", "w") as ft, open(out / "sft_val.jsonl", "w") as fv:
        for e in examples:
            (fv if e["scenario"] in val_ids else ft).write(json.dumps({"messages": e["messages"]}, ensure_ascii=False) + "\n")
    stats = {"dialogues_in": len(dialogues), "dialogues_kept": kept_d, "turn_examples": len(examples),
             "val_dialogues": len(val_ids), "rejected_turn_violations": dict(viol)}
    (out / "sft_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("data/train"))
    ap.add_argument("--min-judge", type=int, default=80)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.paths, a.out, a.min_judge, a.val_frac, a.seed)
