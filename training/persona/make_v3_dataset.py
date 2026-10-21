"""v3 training set = the agent's verified SFT turns + the supplier-persona data, so ONE small model plays either role
(the system prompt decides which). DPO pairs: persona pairs (injected persona failures) + the agent's v2 pairs.
Inputs : data/train/{sft_train,sft_val}.jsonl, data/dpo_v2/dpo_pairs.jsonl, data/persona_train/*.jsonl
Output : data/train_v3/{sft_train,sft_val,dpo_pairs}.jsonl + stats.json   (upload as Kaggle dataset asha-train-v3)
usage: python -m training.persona.make_v3_dataset"""
import json
import random
from pathlib import Path

OUT = Path("data/train_v3")
read = lambda p: [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []


def main():
    rng = random.Random(0)
    agent_tr, agent_va = read("data/train/sft_train.jsonl"), read("data/train/sft_val.jsonl")
    pers_tr, pers_va = read("data/persona_train/sft_train.jsonl"), read("data/persona_train/sft_val.jsonl")
    keep = lambda r: {"messages": r["messages"]}
    # the agent set is small: repeat it so the persona data doesn't wash out what the agent learned
    rep = max(1, round(len(pers_tr) / max(1, len(agent_tr)) / 3))
    train = [keep(r) for r in agent_tr] * rep + [keep(r) for r in pers_tr]
    rng.shuffle(train)
    val = [keep(r) for r in agent_va] + [keep(r) for r in pers_va][:60]
    pairs = [{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in read("data/persona_train/dpo_pairs.jsonl")] + \
            [{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in read("data/dpo_v2/dpo_pairs.jsonl")]
    agent_pairs = [{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in read("data/dpo_v2/dpo_pairs.jsonl")]
    persona_pairs = [p for p in pairs if p not in agent_pairs]
    rng.shuffle(persona_pairs)
    # GPU budget (Kaggle T4): ~2,000 pairs x 1 epoch fits in about an hour; all agent pairs kept
    pairs = agent_pairs + persona_pairs[: max(0, 2000 - len(agent_pairs))]
    rng.shuffle(pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft_train", train), ("sft_val", val), ("dpo_pairs", pairs)):
        (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    stats = {"agent_train": len(agent_tr), "agent_repeat": rep, "persona_train": len(pers_tr), "sft_train": len(train),
             "sft_val": len(val), "dpo_pairs": len(pairs)}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    main()
