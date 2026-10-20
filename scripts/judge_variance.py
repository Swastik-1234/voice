"""How stable is the practice-call score? Re-score saved calls N times with one evaluator and report the spread
of the overall and of each criterion. Groq by default (no paid credit); ALLOW_PAID_BATCH=1 uses the production judge.
usage: python scripts/judge_variance.py <call_id> [<call_id> ...] [--n 5]"""
import argparse, asyncio, json, statistics, sys
sys.path.insert(0, ".")
from app.analysis import scorecard  # noqa: E402
from app.config import settings  # noqa: E402
from app.providers import make_judge_llm  # noqa: E402
from app.providers.llm_openai import chain  # noqa: E402


async def main(a):
    llm = make_judge_llm() if settings.allow_paid_batch else chain(settings.gym_judge_llm, max_retries=3)
    out = {}
    for cid in a.calls:
        rec = json.loads((settings.calls_dir / f"{cid}.json").read_text())
        runs = []
        for _ in range(a.n):
            j = await scorecard.judge(llm, rec)
            runs.append({"overall": j.get("overall"), **{k: (v or {}).get("score") for k, v in (j.get("scores") or {}).items()}})
        ov = [r["overall"] for r in runs if r["overall"] is not None]
        out[cid] = {"overall": ov, "range": (max(ov) - min(ov)) if ov else None,
                    "stdev": round(statistics.pstdev(ov), 1) if len(ov) > 1 else None, "runs": runs}
        print(cid, rec["context"].get("name"), "overall", ov, "range", out[cid]["range"], flush=True)
    if a.out:
        open(a.out, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("calls", nargs="+")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out")
    asyncio.run(main(ap.parse_args()))
