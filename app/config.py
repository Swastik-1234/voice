"""Central configuration. Every provider is chosen here, so swapping
Deepgram -> local Whisper or Groq -> a fine-tuned local model is a one-line change."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass
class Settings:
    # --- providers ---
    stt_provider: str = os.getenv("STT_PROVIDER", "deepgram")      # deepgram | whisper_local
    # each ROLE is a fallback chain of provider:model (see app/providers/llm_openai.py)
    tts_provider: str = os.getenv("TTS_PROVIDER", "cartesia")      # cartesia | local

    deepgram_api_key: str = os.getenv("DEEPGRAM_API_KEY", "")
    deepgram_model: str = os.getenv("DEEPGRAM_MODEL", "nova-3")
    deepgram_language: str = os.getenv("DEEPGRAM_LANGUAGE", "multi")  # Hindi-English code-switching

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    sarvam_api_key: str = os.getenv("SARVAM_API_KEY", "")
    # Chosen by scripts/bench_llm.py (2026-10-13): Sarvam 105b-conversations had the best Hinglish (correct
    # gender agreement, natural confirmations) at 200-440 ms first token, vs Groq qwen 340-510 ms whose
    # free tier (8k tokens/min, 200k/day) we kept exhausting. Groq stays as a fallback with separate quota.
    talker: str = os.getenv("TALKER", "sarvam:sarvam-105b-conversations,groq:openai/gpt-oss-20b")
    state_llm: str = os.getenv("STATE_LLM", "groq:openai/gpt-oss-120b,sarvam:sarvam-105b")
    judge_llm: str = os.getenv("JUDGE_LLM", "sarvam:sarvam-105b,groq:openai/gpt-oss-120b")
    # batch jobs (gym, data generation): Sarvam first - it limits requests/min, not tokens/min
    gym_caller_llm: str = os.getenv("GYM_CALLER_LLM", "sarvam:sarvam-105b,groq:openai/gpt-oss-20b")
    gym_state_llm: str = os.getenv("GYM_STATE_LLM", "sarvam:sarvam-105b,groq:openai/gpt-oss-120b")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    vllm_base_url: str = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")

    cartesia_api_key: str = os.getenv("CARTESIA_API_KEY", "")
    cartesia_model: str = os.getenv("CARTESIA_MODEL", "sonic-3")
    cartesia_version: str = os.getenv("CARTESIA_VERSION", "2025-04-16")

    # --- audio ---
    mic_sample_rate: int = 16000      # browser sends 16 kHz PCM16 mono
    tts_sample_rate: int = 24000      # we ask TTS for 24 kHz PCM16 mono

    # --- turn-taking (milliseconds) ---
    vad_threshold: float = 0.5
    endpoint_silence_ms: int = 400        # silence after a complete-sounding phrase
    endpoint_silence_incomplete_ms: int = 1100  # silence after "aur...", "toh...", "500..." etc.
    bargein_min_speech_ms: int = 350      # user must talk this long to interrupt the agent

    calls_dir: Path = field(default_factory=lambda: ROOT / "data" / "calls")


settings = Settings()
