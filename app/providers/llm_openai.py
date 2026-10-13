"""Any OpenAI-compatible chat endpoint: Groq (cloud), Ollama (local, incl. our fine-tuned model), vLLM...

That single interface is what lets us A/B the base model vs our LoRA/DPO model by config.
"""
from __future__ import annotations

import json
import re

from openai import AsyncOpenAI

from app.config import settings
from app.providers.base import LLM


def make_client(provider: str, max_retries: int = 2) -> AsyncOpenAI:
    if provider == "groq":
        # the SDK honours Groq's retry-after header on 429s; batch jobs pass a higher max_retries
        return AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=settings.groq_api_key,
                           max_retries=max_retries)
    if provider == "ollama":
        return AsyncOpenAI(base_url=settings.ollama_base_url, api_key="ollama")
    raise ValueError(f"unknown llm provider {provider}")


def extra_for(model: str) -> dict:
    """Reasoning models must not 'think out loud' in the voice path."""
    if "gpt-oss" in model:
        return {"reasoning_effort": "low", "include_reasoning": False}
    if "qwen3" in model:
        return {"reasoning_effort": "none"}
    return {}


class OpenAICompatLLM(LLM):
    def __init__(self, provider: str | None = None, model: str | None = None, max_retries: int = 2):
        self.provider = provider or settings.llm_provider
        self.client = make_client(self.provider, max_retries)
        self.model = model or settings.llm_model

    async def complete(self, messages, model: str | None = None, temperature: float = 0.7, max_tokens: int = 300) -> str:
        model = model or self.model
        resp = await self.client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
            extra_body=extra_for(model) if self.provider == "groq" else None)
        return resp.choices[0].message.content or ""

    async def stream(self, messages, temperature: float = 0.6, max_tokens: int = 220, model: str | None = None):
        model = model or self.model
        resp = await self.client.chat.completions.create(
            model=model, messages=messages, stream=True, temperature=temperature, max_tokens=max_tokens,
            extra_body=extra_for(model) if self.provider == "groq" else None)
        async for chunk in resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def complete_json(self, messages, model: str | None = None, temperature: float = 0.0,
                            max_tokens: int = 1500, reasoning: str = "low") -> dict:
        """JSON output. Reasoning tokens count against max_tokens, so budget generously; on a
        validation failure retry once without strict JSON mode and parse leniently."""
        model = model or self.model
        extra = extra_for(model) if self.provider == "groq" else {}
        if "gpt-oss" in model:
            extra = {"reasoning_effort": reasoning, "include_reasoning": False}
        try:
            resp = await self.client.chat.completions.create(
                model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                response_format={"type": "json_object"}, extra_body=extra or None)
        except Exception:
            resp = await self.client.chat.completions.create(
                model=model, messages=messages + [{"role": "user", "content": "Reply with ONLY the JSON object."}],
                temperature=temperature, max_tokens=max_tokens, extra_body=extra or None)
        return parse_json(resp.choices[0].message.content or "{}")


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0)) if m else {}
