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
    llm_provider: str = os.getenv("LLM_PROVIDER", "groq")          # groq | ollama | any OpenAI-compatible
    tts_provider: str = os.getenv("TTS_PROVIDER", "cartesia")      # cartesia | local

    deepgram_api_key: str = os.getenv("DEEPGRAM_API_KEY", "")
    deepgram_model: str = os.getenv("DEEPGRAM_MODEL", "nova-3")
    deepgram_language: str = os.getenv("DEEPGRAM_LANGUAGE", "multi")  # Hindi-English code-switching

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    # chosen by scripts/bench_llm.py: qwen3.8-27b had the lowest time-to-first-token (~400 ms) and the
    # cleanest short Hinglish; gpt-oss is slower and emits markdown, but reasons better -> judge.
    llm_model: str = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
    llm_fallback_model: str = os.getenv("LLM_FALLBACK_MODEL", "openai/gpt-oss-20b")  # separate rate-limit bucket
    # Groq free tier = 8k tokens/min PER MODEL, so each job gets its own model (= its own quota bucket)
    llm_fast_model: str = os.getenv("LLM_FAST_MODEL", "openai/gpt-oss-120b")    # background state extraction
    judge_model: str = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")          # scorecards, audits, data labels
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

    cartesia_api_key: str = os.getenv("CARTESIA_API_KEY", "")
    cartesia_model: str = os.getenv("CARTESIA_MODEL", "sonic-3")
    cartesia_version: str = os.getenv("CARTESIA_VERSION", "2025-04-16")

    # --- audio ---
    mic_sample_rate: int = 16000      # browser sends 16 kHz PCM16 mono
    tts_sample_rate: int = 24000      # we ask TTS for 24 kHz PCM16 mono

    # --- turn-taking (milliseconds) ---
    vad_threshold: float = 0.5
    endpoint_silence_ms: int = 550        # silence after a complete-sounding phrase
    endpoint_silence_incomplete_ms: int = 1300  # silence after "aur...", "toh...", "500..." etc.
    bargein_min_speech_ms: int = 350      # user must talk this long to interrupt the agent

    calls_dir: Path = field(default_factory=lambda: ROOT / "data" / "calls")


settings = Settings()
