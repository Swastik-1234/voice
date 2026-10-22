"""Central configuration. Every provider is chosen here, so swapping
Deepgram -> local Whisper or Groq -> a fine-tuned local model is a one-line change."""
import os

# PyTorch (Kokoro TTS) and onnxruntime (Silero VAD) each ship an OpenMP runtime; on macOS loading both in one
# process aborts ("OMP: Error #15") unless duplicates are allowed. Must be set before either library loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# PROFILE=offline -> everything on-device (Apple Silicon): MLX-Whisper STT, MLX LLM server, Kokoro TTS.
OFFLINE = os.getenv("PROFILE", "") == "offline"
LOCAL_LLM = os.getenv("LOCAL_LLM", "mlx:mlx-community/Qwen3-4B-Instruct-2507-4bit")


@dataclass(frozen=True)
class TurnTaking:
    """Every turn-taking threshold in one place (they were literals spread across session.py). Values are the
    measured ones; see docs/SYSTEM_DESIGN.md §4-6 for where each came from."""
    vad_speech_start_ms: int = 96          # VAD speech run before a segment starts
    vad_speech_end_ms: int = 200           # VAD silence that ends a segment (and triggers Finalize)
    min_word_conf: float = 0.4             # below: usually noise hallucinations ("Carro, carro" from a fan)
    near_field_ratio: float = 0.33         # word quieter than this x caller level while agent speaks = background
    soft_pause_min_speech_ms: int = 300    # stage-1 barge-in: caller voice this long over the agent -> pause
    soft_pause_level_ratio: float = 0.6    # ... and at least this loud vs the caller's own level
    soft_pause_resume_after_s: float = 1.3 # no confirming words within this -> resume (false alarm)
    soft_pause_quiet_s: float = 0.6        # ... and the caller has been quiet this long
    soft_pause_max_false: int = 2          # false pauses per reply before soft-pause switches off (echo)
    barge_recent_burst_s: float = 1.5      # STT words from a burst that ended this recently still count
    barge_min_burst_s: float = 0.3         # shortest burst that can barge in
    loud_word_min_s: float = 0.4           # one word barges in if the burst is this long ...
    loud_word_level_ratio: float = 0.6     # ... and this loud
    continuation_gap_s: float = 0.8        # words this soon after a commit continue the same sentence
    rescue_min_burst_s: float = 0.2        # missed-answer rescue: shortest real speech burst
    rescue_finalize_after_s: float = 0.5   # silence before forcing Finalize
    rescue_batch_after_s: float = 0.7      # then wait this long before batch re-recognition
    rescue_floor_rms: float = 1500.0       # loudness floor before the caller's level is calibrated
    rescue_min_conf: float = 0.8           # batch result accepted only above this confidence
    # holding the floor (3-state turn detector): the caller is mid-thought ("मुझे वो... अं") or asked for a moment
    hold_nudge_ms: int = 2200              # silence while holding -> one short nudge ("जी, बोलिए…"), keep listening
    hold_max_ms: int = 5000                # ... then answer what was said
    hold_request_max_ms: int = 12000       # "एक मिनट रुकिए": acknowledge at once, wait this long


@dataclass
class Settings:
    # --- providers ---
    stt_provider: str = os.getenv("STT_PROVIDER", "whisper_local" if OFFLINE else "deepgram")      # deepgram | whisper_local
    # each ROLE is a fallback chain of provider:model (see app/providers/llm_openai.py)
    tts_provider: str = os.getenv("TTS_PROVIDER", "local" if OFFLINE else "sarvam")   # sarvam | cartesia | local      # cartesia | local

    deepgram_api_key: str = os.getenv("DEEPGRAM_API_KEY", "")
    deepgram_model: str = os.getenv("DEEPGRAM_MODEL", "nova-3")
    # "hi", not "multi": streaming multi NEVER emitted a lone "हां" (0/3 live clips) and heard बीस as "This", Indore as
    # "In there"; hi got 6/6. On the 150-clip Hinglish test set hi also raised quantity accuracy 76% -> 85% and removed
    # all 13 spurious "₹". English words still come through (in Devanagari or Roman), which the pipeline handles.
    deepgram_language: str = os.getenv("DEEPGRAM_LANGUAGE", "hi")

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    sarvam_api_key: str = os.getenv("SARVAM_API_KEY", "")
    sarvam_rpm: float = float(os.getenv("SARVAM_RPM", "36"))     # account limit ~40 req/min; stay under it
    # Chosen by scripts/bench_llm.py (2026-10-13): Sarvam 105b-conversations had the best Hinglish (correct
    # gender agreement, natural confirmations) at 200-440 ms first token, vs Groq qwen 340-510 ms whose
    # free tier (8k tokens/min, 200k/day) we kept exhausting. Groq stays as a fallback with separate quota.
    talker: str = os.getenv("TALKER", LOCAL_LLM if OFFLINE else "sarvam:sarvam-105b-conversations,mlx:asha-student,groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-20b")
    # ^ when Sarvam fails or runs out of credit, OUR fine-tuned supplier/agent model answers next (persona SFT v3,
    #   LoRA on Qwen3-4B, fused, MLX: python -m app.local_llm_server --model models/asha-sft-v3-fused): 0.7-1.0 s first
    #   token on an M4 at full power, fair in simulation (expert 2/5 meetings, weak 0/5; RESULTS §19). Groq after it:
    #   its free tier rate-limits (it did during that test). Not running -> skipped instantly.
    # on-device: no background LLM state tracker (one laptop GPU is reserved for the reply; local hints still run)
    state_llm: str = os.getenv("STATE_LLM", "none" if OFFLINE else "groq:openai/gpt-oss-120b,sarvam:sarvam-105b")
    judge_llm: str = os.getenv("JUDGE_LLM", LOCAL_LLM if OFFLINE else "sarvam:sarvam-105b,groq:openai/gpt-oss-120b,groq:qwen/qwen3.8-27b")
    # batch jobs (gym, data generation): Sarvam first - it limits requests/min, not tokens/min
    # batch jobs stay OFF the paid Sarvam credit (reserved for live calls + voice): Groq first
    gym_caller_llm: str = os.getenv("GYM_CALLER_LLM", "groq:openai/gpt-oss-20b,groq:qwen/qwen3.8-27b")
    # Batch jobs (gym, simulations, rescoring) never spend the paid Sarvam credit unless ALLOW_PAID_BATCH=1: a round of
    # trainer simulations once used up the whole live-call credit.
    allow_paid_batch: bool = os.getenv("ALLOW_PAID_BATCH", "0") == "1"
    gym_talker_llm: str = os.getenv("GYM_TALKER_LLM", "groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-120b")
    gym_state_llm: str = os.getenv("GYM_STATE_LLM", "groq:openai/gpt-oss-120b,groq:openai/gpt-oss-20b")
    gym_judge_llm: str = os.getenv("GYM_JUDGE_LLM", "groq:openai/gpt-oss-120b,groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-20b")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    vllm_base_url: str = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    mlx_base_url: str = os.getenv("MLX_BASE_URL", "http://localhost:8081/v1")
    local_tts_url: str = os.getenv("LOCAL_TTS_URL", "http://localhost:8082")
    # our Hinglish fine-tune (real-voice quantity accuracy 88% vs 12% for base turbo) when it has been built
    whisper_local_model: str = os.getenv("WHISPER_LOCAL_MODEL", str(ROOT / "models" / "whisper-hinglish-mlx")
                                         if (ROOT / "models" / "whisper-hinglish-mlx").exists()
                                         else "mlx-community/whisper-large-v3-turbo")
    # live re-decoding while the caller speaks: nice partial captions, but it hogs a laptop GPU shared with the LLM
    whisper_interim: bool = os.getenv("WHISPER_INTERIM", "0") == "1"

    cartesia_api_key: str = os.getenv("CARTESIA_API_KEY", "")
    sarvam_tts_model: str = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
    sarvam_tts_pace: float = float(os.getenv("SARVAM_TTS_PACE", "1.3"))    # 0.95 felt slow; at 1.2 a caller asked "speed increase" twice (20 Oct)
    cartesia_model: str = os.getenv("CARTESIA_MODEL", "sonic-3")
    cartesia_version: str = os.getenv("CARTESIA_VERSION", "2025-04-16")

    # --- audio ---
    mic_sample_rate: int = 16000      # browser sends 16 kHz PCM16 mono
    tts_sample_rate: int = 24000      # we ask TTS for 24 kHz PCM16 mono

    # --- turn-taking (milliseconds) ---
    vad_threshold: float = 0.5
    endpoint_silence_ms: int = 400        # silence after a complete-sounding phrase
    endpoint_silence_incomplete_ms: int = 1100  # silence after "aur...", "toh...", "500..." etc.
    endpoint_silence_confident_ms: int = 200     # the trained turn detector is sure the caller has finished
    endpoint_silence_pitch_ms: int = 500         # practice calls: the human pitches in sentences with short pauses
    endpoint_silence_uncertain_ms: int = 800     # the detector is unsure: real mid-sentence pauses are p99 0.77 s
    endpoint_silence_question_ms: int = 300      # ... but a finished question ("...कैसा चल रहा है?") hands over the turn
    turn_model: bool = os.getenv("TURN_MODEL", "1") == "1"
    tt: TurnTaking = field(default_factory=TurnTaking)
    silence_timeout_s: float = float(os.getenv("SILENCE_TIMEOUT_S", "9"))    # caller silent -> check in, then close
    max_call_s: float = float(os.getenv("MAX_CALL_S", "600"))               # 10 min hard stop (Vapi default)
    llm_hedge_s: float = float(os.getenv("LLM_HEDGE_S", "0.9"))   # talker silent this long -> race the next model (0 = off)
    speculate: bool = os.getenv("SPECULATE", "0") == "1"   # speculative reply drafts (measured: no gain, see session)

    calls_dir: Path = field(default_factory=lambda: ROOT / "data" / "calls")
    # --- public deployment ---
    access_code: str = os.getenv("ACCESS_CODE", "")             # set -> every page, API and call needs the code
    call_library: bool = os.getenv("CALL_LIBRARY", "on") == "on"  # off -> recordings/transcripts never served
    # live A/B (INDUSTRY_DESIGN P8): "<name>:<setting>=<A>|<B>", e.g. "barge:soft_pause_min_speech_ms=300|450".
    # Each call gets arm A or B at random; Analytics compares the arms. Any TurnTaking field, silence_timeout_s, or
    # speculate (early reply drafts: "drafts:speculate=0|1").
    ab_experiment: str = os.getenv("AB_EXPERIMENT", "")
    # Exotel Voicebot applet -> wss://<user>:<pass>@host/exotel/ws?mode=trainer&scenario=sunil_angry (Exotel sends
    # the credentials as Basic auth). Unset = phone endpoint off.
    exotel_auth: str = os.getenv("EXOTEL_AUTH", "")


settings = Settings()
