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
    vad_speech_end_ms: int = 200           # VAD silence that ends a segment
    finalize_after_ms: int = 128           # VAD silence that asks the STT for its final NOW (it flushes everything heard;
                                           # the turn decision still waits for its own budget): finals arrive ~70 ms sooner
    min_word_conf: float = 0.4             # below: usually noise hallucinations ("Carro, carro" from a fan)
    near_field_ratio: float = 0.33         # word quieter than this x caller level while agent speaks = background
    soft_pause_min_speech_ms: int = 300    # stage-1 barge-in: caller voice this long over the agent -> pause
    soft_pause_level_ratio: float = 0.6    # ... and at least this loud vs the caller's own level
    soft_pause_resume_after_s: float = 1.3 # no confirming words within this -> resume (false alarm)
    answer_over_question_min_s: float = 0.25   # caller voice this long while we ask a question = the answer: stop, don't resume
    soft_pause_quiet_s: float = 0.6        # ... and the caller has been quiet this long
    soft_pause_max_false: int = 2          # false pauses per reply before soft-pause switches off (echo)
    soft_pause_echo_ratio: float = 1.6     # ... and this much louder than the loud parts (p90) of the agent's own echo
    soft_pause_abs_rms: float = 1200.0     # before the caller's level is known: a voice this loud may pause the agent
    barge_recent_burst_s: float = 1.5      # STT words from a burst that ended this recently still count
    barge_min_burst_s: float = 0.3         # shortest burst that can barge in
    loud_word_min_s: float = 0.4           # one word barges in if the burst is this long ...
    loud_word_level_ratio: float = 0.6     # ... and this loud
    continuation_gap_s: float = 0.8        # words this soon after a commit continue the same sentence
    continuation_max_played_s: float = 1.5 # ... and reopen the turn if the agent has spoken less than this of its reply
    rescue_min_burst_s: float = 0.2        # missed-answer rescue: shortest real speech burst
    rescue_finalize_after_s: float = 0.5   # silence before forcing Finalize
    rescue_batch_after_s: float = 0.7      # then wait this long before batch re-recognition
    rescue_floor_rms: float = 1500.0       # loudness floor before the caller's level is calibrated
    # the phone line (Exotel 8 kHz): callers measured at 0.54x the browser mic (caller p75 RMS per call, median 1328
    # on 18 phone calls vs 2462 on 169 browser calls, 2026-12-08), so the same two floors scaled by that ratio
    phone_soft_pause_abs_rms: float = 650.0
    phone_rescue_floor_rms: float = 810.0
    rescue_min_conf: float = 0.8           # batch result accepted only above this confidence
    # holding the floor (3-state turn detector): the caller is mid-thought ("मुझे वो... अं") or asked for a moment
    hold_nudge_ms: int = 2200              # silence while holding -> one short nudge ("जी, बोलिए…"), keep listening
    hold_max_ms: int = 5000                # ... then answer what was said
    hold_request_max_ms: int = 12000       # "एक मिनट रुकिए": acknowledge at once, wait this long


@dataclass
class Settings:
    # --- providers ---
    # LiveKit (WebRTC browser calls): the agent joins LIVEKIT_URL; browsers use LIVEKIT_PUBLIC_URL (defaults to the same)
    livekit_url: str = os.getenv("LIVEKIT_URL", "")
    livekit_public_url: str = os.getenv("LIVEKIT_PUBLIC_URL", "")
    livekit_api_key: str = os.getenv("LIVEKIT_API_KEY", "")
    livekit_api_secret: str = os.getenv("LIVEKIT_API_SECRET", "")
    # PROVIDERS=fake: every AI call scripted (STT, LLM, TTS, judge, audit) for infrastructure drills; never in production
    fake_providers: bool = os.getenv("PROVIDERS", "") == "fake"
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
    # bulbul:v4-flash won a blind listening test on 13 real agent lines (2026-12-08): 4.92/5 and best on 13 of 13, vs 1.92
    # for v3 at pace 1.3 with trimmed pauses. v4 speaks naturally fast at its default pace (15.9 chars/s at 1.0 vs v3's
    # 9.8), so the pace that v3 needed (1.3) is not needed any more. SARVAM_TTS_MODEL=bulbul:v3 goes back.
    sarvam_tts_model: str = os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash")
    sarvam_tts_pace: float = float(os.getenv("SARVAM_TTS_PACE", "1.0" if os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash").startswith("bulbul:v4") else "1.3"))
    cartesia_model: str = os.getenv("CARTESIA_MODEL", "sonic-3")
    cartesia_version: str = os.getenv("CARTESIA_VERSION", "2025-04-16")

    # --- audio ---
    mic_sample_rate: int = 16000      # browser sends 16 kHz PCM16 mono
    tts_sample_rate: int = 24000      # we ask TTS for 24 kHz PCM16 mono

    # --- turn-taking (milliseconds) ---
    vad_threshold: float = 0.5
    # Lower than they used to be (400 / 800 / 500): an early commit now costs nothing audible, because a caller who
    # goes on within continuation_gap_s reopens the same turn (tests/test_realtime.py), so the budgets buy speed.
    endpoint_silence_ms: int = 250        # silence after a complete-sounding phrase
    endpoint_silence_incomplete_ms: int = 1100  # silence after "aur...", "toh...", "500..." etc.
    endpoint_silence_confident_ms: int = 200     # the trained turn detector is sure the caller has finished
    endpoint_silence_pitch_ms: int = 350         # practice calls: the human pitches in sentences with short pauses
    endpoint_silence_uncertain_ms: int = 550     # the detector is unsure (real mid-sentence pauses: p50 0.54 s, p99 0.77 s)
    endpoint_silence_question_ms: int = 300      # ... but a finished question ("...कैसा चल रहा है?") hands over the turn
    turn_model: bool = os.getenv("TURN_MODEL", "1") == "1"
    tt: TurnTaking = field(default_factory=TurnTaking)
    silence_timeout_s: float = float(os.getenv("SILENCE_TIMEOUT_S", "9"))    # caller silent -> check in, then close
    max_call_s: float = float(os.getenv("MAX_CALL_S", "600"))               # 10 min hard stop (Vapi default)
    # drafted turns: synthesise the reply's first phrase during the caller's silence, release it at the commit
    prefetch_voice: bool = os.getenv("PREFETCH_VOICE", "1") == "1"
    llm_hedge_s: float = float(os.getenv("LLM_HEDGE_S", "0.9"))   # talker silent this long -> race the next model (0 = off)
    speculate: bool = os.getenv("SPECULATE", "1") == "1"   # draft the reply on the interim while the STT final is in flight

    # CALLS_DIR: a hosted deploy points this at its persistent disk (the container's own disk is wiped on restart)
    calls_dir: Path = field(default_factory=lambda: Path(os.getenv("CALLS_DIR", str(ROOT / "data" / "calls"))))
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
    # Exotel dynamic Voicebot URL (/exotel/voicebot): Exotel asks it for each call's stream address; the call is
    # checked against Exotel's API (API key/token from the dashboard's API Credentials page) before a one-call
    # token is issued, so the applet's URL carries no secret.
    exotel_sid: str = os.getenv("EXOTEL_SID", "")
    exotel_api_key: str = os.getenv("EXOTEL_API_KEY", "")
    exotel_api_token: str = os.getenv("EXOTEL_API_TOKEN", "")
    exotel_subdomain: str = os.getenv("EXOTEL_SUBDOMAIN", "api.exotel.com")   # api.in.exotel.com for the Mumbai cluster
    # "Call my phone" through Exotel: the flow (App Bazaar app id) whose Voicebot connects to us, and the ExoPhone
    # the call comes from (on a trial account, the shared trial number; calls go only to your verified number)
    exotel_flow_id: str = os.getenv("EXOTEL_FLOW_ID", "")
    exotel_caller_id: str = os.getenv("EXOTEL_CALLER_ID", "")
    # Twilio (app/telephony/twilio.py): "Call my phone" from the console and inbound calls to the Twilio number.
    # All three set = phone calls on. PUBLIC_URL is how Twilio reaches this server (https://...); unset = the host
    # the console was opened on, when that is not localhost (a tunnel link works).
    twilio_account_sid: str = os.getenv("TWILIO_ACCOUNT_SID", "")
    twilio_auth_token: str = os.getenv("TWILIO_AUTH_TOKEN", "")
    twilio_from: str = os.getenv("TWILIO_FROM", "")          # the Twilio number calls come from (E.164)
    public_url: str = os.getenv("PUBLIC_URL", "").rstrip("/")
    # SignalWire: Twilio's call protocol (same stream WebSocket, same REST shape) on their own API host. Space is
    # "<name>.signalwire.com"; project ID and API token from the dashboard's API page. Used instead of Twilio when set.
    signalwire_space: str = os.getenv("SIGNALWIRE_SPACE", "").removeprefix("https://").rstrip("/")
    signalwire_project_id: str = os.getenv("SIGNALWIRE_PROJECT_ID", "")
    signalwire_token: str = os.getenv("SIGNALWIRE_TOKEN", "")
    signalwire_from: str = os.getenv("SIGNALWIRE_FROM", "")
    # Vonage (app/telephony/vonage.py): a Voice application (dashboard > Applications) with its private key, and a
    # Vonage number to call from. Preferred over Twilio when both are set (PHONE_PROVIDER=twilio|vonage to choose).
    vonage_application_id: str = os.getenv("VONAGE_APPLICATION_ID", "")
    vonage_private_key: str = os.getenv("VONAGE_PRIVATE_KEY", "")     # path to private.key, or the PEM itself
    vonage_from: str = os.getenv("VONAGE_FROM", "")
    vonage_inbound: bool = os.getenv("VONAGE_INBOUND", "off") == "on"  # serve /vonage/answer for calls to the number
    phone_provider: str = os.getenv("PHONE_PROVIDER", "")

    # --- platform (app/platform): every backing service has a zero-setup default and a production one ---
    # Postgres in production ("postgresql+asyncpg://user:pass@host/db"); SQLite file by default
    database_url: str = os.getenv("DATABASE_URL", f"sqlite+aiosqlite:///{ROOT / 'data' / 'platform.db'}")
    # Redis = event bus (streams), live call state and the worker registry; unset = in-process equivalents
    redis_url: str = os.getenv("REDIS_URL", "")
    # recordings and full call records: "s3://bucket/prefix" (S3/MinIO, S3_ENDPOINT_URL for MinIO) or a local dir.
    # The default keeps today's layout (data/calls/<id>.json|.wav) so the gym and scripts read the same files.
    blob_url: str = os.getenv("BLOB_URL", str(ROOT / "data"))
    # process role: "all" = gateway + one call worker + bus consumers in one process (local default);
    # "gateway" | "worker" | "consumers" when split (needs REDIS_URL so they can find each other)
    role: str = os.getenv("ROLE", "all")
    worker_capacity: int = int(os.getenv("WORKER_CAPACITY", "20"))       # concurrent calls one call worker takes
    worker_url: str = os.getenv("WORKER_URL", "")                         # how the gateway reaches this worker (ws://host:port)
    internal_token: str = os.getenv("INTERNAL_TOKEN", "")                 # gateway -> worker shared secret when split


settings = Settings()
