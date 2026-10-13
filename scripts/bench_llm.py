"""Benchmark candidate LLMs on a real agent turn: time-to-first-spoken-token + output quality."""
import asyncio, sys, time
sys.path.insert(0, ".")
from openai import AsyncOpenAI
from app.config import settings
from app.agent.playbooks import make_playbook
from app.agent.state import hints_for_turn

client = AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=settings.groq_api_key)
pb = make_playbook("buyer_qualification", "Capacitor")
user = "haan ji bol raha hoon, mujhe compressor chahiye 500"
msgs = [{"role": "system", "content": pb.system_prompt()},
        {"role": "assistant", "content": pb.opening},
        {"role": "user", "content": user},
        {"role": "system", "content": hints_for_turn(pb, user, 0.9, 0)}]

async def run(model, extra):
    t0 = time.perf_counter(); first = None; out = ""
    r = await client.chat.completions.create(model=model, messages=msgs, stream=True, temperature=0.6,
                                             max_tokens=400, extra_body=extra)
    async for c in r:
        d = c.choices[0].delta if c.choices else None
        if d and d.content:
            if first is None: first = time.perf_counter() - t0
            out += d.content
    return first, time.perf_counter() - t0, out

async def main():
    cands = [("openai/gpt-oss-120b", {"reasoning_effort": "low", "include_reasoning": False}),
             ("openai/gpt-oss-20b", {"reasoning_effort": "low", "include_reasoning": False}),
             ("qwen/qwen3.8-27b", {"reasoning_effort": "none"})]
    for model, extra in cands:
        for i in range(3):
            try:
                f, tot, out = await run(model, extra)
                print(f"{model:24s} ttft={f*1000 if f else -1:6.0f}ms total={tot*1000:6.0f}ms | {out.strip()[:160]}")
            except Exception as e:
                print(model, "ERR", str(e)[:200]); break
asyncio.run(main())
