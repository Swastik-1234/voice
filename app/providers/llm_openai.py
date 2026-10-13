"""Any OpenAI-compatible chat endpoint: Groq (cloud), Ollama (local, incl. our fine-tuned model), vLLM...

That single interface is what lets us A/B the base model vs our LoRA/DPO model by config.
"""
from __future__ import annotations

import json
import re

from openai import AsyncOpenAI

from app.config import settings
from app.providers.base import LLM


def make_client(provider: str) -> AsyncOpenAI:
    if provider == "groq":
        return AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=settings.groq_api_key)
    if provider == "ollama":
        return AsyncOpenAI(base_url=settings.ollama_base_url, api_key="ollama")
    raise ValueError(f"unknown llm provider {provider}")


class OpenAICompatLLM(LLM):
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.client = make_client(provider or settings.llm_provider)
        self.model = model or settings.llm_model

    async def stream(self, messages, temperature: float = 0.6, max_tokens: int = 220, model: str | None = None):
        resp = await self.client.chat.completions.create(
            model=model or self.model, messages=messages, stream=True,
            temperature=temperature, max_tokens=max_tokens)
        async for chunk in resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def complete_json(self, messages, model: str | None = None, temperature: float = 0.0,
                            max_tokens: int = 600) -> dict:
        resp = await self.client.chat.completions.create(
            model=model or self.model, messages=messages, temperature=temperature,
            max_tokens=max_tokens, response_format={"type": "json_object"})
        return parse_json(resp.choices[0].message.content or "{}")


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0)) if m else {}
