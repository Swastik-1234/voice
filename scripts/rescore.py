"""Re-run the post-call scorecard for a saved call: python scripts/rescore.py <call_id>"""
import asyncio, json, sys
sys.path.insert(0, ".")
from app.analysis import scorecard
from app.config import settings
from app.providers import make_judge_llm

async def main(cid):
    rec = json.loads((settings.calls_dir / f"{cid}.json").read_text())
    from app.providers.llm_openai import chain
    llm = make_judge_llm() if settings.allow_paid_batch else chain(settings.gym_judge_llm, max_retries=2)
    card = await scorecard.build(llm, rec)
    (settings.calls_dir / f"{cid}.score.json").write_text(json.dumps(card, ensure_ascii=False, indent=2))
    j = card["judge"]
    print("overall", j.get("overall"), "| outcome", j.get("outcome"), "|", j.get("summary"))
    for k, v in (j.get("scores") or {}).items(): print(f"  {k:24s} {v.get('score')}  {v.get('evidence','')[:90]}")
asyncio.run(main(sys.argv[1]))
