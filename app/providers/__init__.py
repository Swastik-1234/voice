"""Provider factory: the ONLY place that knows which vendor/model is used."""
from __future__ import annotations

from app.config import settings


def make_stt_factory():
    if settings.stt_provider == "deepgram":
        from app.providers.stt_deepgram import DeepgramSTT
        return DeepgramSTT
    if settings.stt_provider == "whisper_local":
        from app.providers.stt_whisper_local import WhisperLocalSTT
        return WhisperLocalSTT
    raise ValueError(settings.stt_provider)


def make_tts():
    if settings.tts_provider == "cartesia":
        from app.providers.tts_cartesia import CartesiaTTS
        return CartesiaTTS()
    if settings.tts_provider == "local":
        from app.providers.tts_local import LocalTTS
        return LocalTTS()
    raise ValueError(settings.tts_provider)


def make_llm():
    from app.providers.llm_openai import OpenAICompatLLM
    return OpenAICompatLLM()


def make_judge_llm():
    """The judge/state-tracker always uses the strong cloud model when available (it's offline from the voice path)."""
    from app.providers.llm_openai import OpenAICompatLLM
    if settings.groq_api_key:
        return OpenAICompatLLM("groq", settings.judge_model)
    return OpenAICompatLLM()
