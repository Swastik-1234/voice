"""Provider factory: the ONLY place that knows which vendor/model is used."""
from __future__ import annotations

from app.config import settings


def make_stt_factory():
    if settings.fake_providers:
        from app.providers.fake import ScriptedSTT
        return ScriptedSTT
    if settings.stt_provider == "deepgram":
        from app.providers.stt_deepgram import DeepgramSTT
        return DeepgramSTT
    if settings.stt_provider == "whisper_local":
        from app.providers.stt_whisper_local import WhisperLocalSTT
        return WhisperLocalSTT
    raise ValueError(settings.stt_provider)


def make_tts():
    if settings.fake_providers:
        from app.providers.fake import FakeTTS
        return FakeTTS()
    if settings.tts_provider == "cartesia":
        from app.providers.tts_cartesia import CartesiaTTS
        from app.providers.tts_fallback import FallbackTTS
        return FallbackTTS(CartesiaTTS())          # on-device Kokoro if Cartesia fails / runs out of credit
    if settings.tts_provider == "sarvam":
        from app.providers.tts_fallback import FallbackTTS
        from app.providers.tts_sarvam import SarvamTTS
        return FallbackTTS(SarvamTTS())            # Bulbul (India-native), Kokoro on-device if it fails
    if settings.tts_provider == "local":
        from app.providers.tts_local import LocalTTS
        return LocalTTS()
    raise ValueError(settings.tts_provider)


def make_llm(on_fallback=None):
    """The talker: low latency, reasoning off."""
    if settings.fake_providers:
        from app.providers.fake import FakeLLM
        return FakeLLM("जी, ठीक है। कितने मीटर चाहिए?")
    from app.providers.llm_openai import chain
    llm = chain(settings.talker, on_fallback=on_fallback)
    if settings.llm_hedge_s > 0 and llm.members[0].provider not in ("mlx", "ollama", "vllm"):
        llm.hedge_s = settings.llm_hedge_s          # race the backup model if the first is silent this long
    return llm


def make_state_llm():
    if settings.fake_providers:
        return None
    if settings.state_llm == "none":
        return None
    from app.providers.llm_openai import chain
    return chain(settings.state_llm, max_retries=2)


def make_judge_llm():
    if settings.fake_providers:
        from app.providers.fake import FakeLLM
        return FakeLLM()
    from app.providers.llm_openai import chain
    return chain(settings.judge_llm, max_retries=3)
