"""Benchmark candidate LLMs on a real agent turn: time-to-first-spoken-token + output quality."""
import asyncio, sys, time
sys.path.insert(0, ".")
from app.config import settings
from app.providers.llm_openai import make_client, extra_for
from app.agent.playbooks import make_playbook
from app.agent.state import hints_for_turn

clients = {"groq": make_client("groq"), "sarvam": make_client("sarvam") if settings.sarvam_api_key else None}
pb = make_playbook("buyer_qualification", "Capacitor")
user = "haan ji bol raha hoon, mujhe compressor chahiye 500"
msgs = [{"role": "system", "content": pb.system_prompt()},
        {"role": "assistant", "content": pb.opening},
        {"role": "user", "content": user},
        {"role": "system", "content": hints_for_turn(pb, user, 0.9, 0)}]

async def run(provider, model, extra):
    t0 = time.perf_counter(); first = None; out = ""
    r = await clients[provider].chat.completions.create(model=model, messages=msgs, stream=True, temperature=0.6,
                                             max_tokens=400, extra_body=extra)
    async for c in r:
        d = c.choices[0].delta if c.choices else None
        if d and d.content:
            if first is None: first = time.perf_counter() - t0
            out += d.content
    return first, time.perf_counter() - t0, out

async def main():
    cands = [("groq", "qwen/qwen3.8-27b"), ("groq", "openai/gpt-oss-20b")]
    if clients["sarvam"]:
        cands += [("sarvam", "sarvam-105b-conversations"), ("sarvam", "sarvam-105b")]
    for provider, model in cands:
        for i in range(3):
            try:
                f, tot, out = await run(provider, model, extra_for(provider, model))
                print(f"{model:24s} ttft={f*1000 if f else -1:6.0f}ms total={tot*1000:6.0f}ms | {out.strip()[:160]}")
            except Exception as e:
                print(model, "ERR", str(e)[:200]); break
asyncio.run(main())
