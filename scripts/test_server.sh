#!/bin/bash
# Credit-free test server for simulations (voice_sim / replay): Groq for the LLM roles, on-device Kokoro voice.
# Never point simulations at the main :8765 server - it spends paid Sarvam credit on every turn.
cd "$(dirname "$0")/.."
pgrep -f "app.local_tts_server" >/dev/null || nohup .venv/bin/python -m app.local_tts_server --port 8082 > data/tts_server.log 2>&1 &
TALKER="groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-20b" STATE_LLM="groq:openai/gpt-oss-20b" \
JUDGE_LLM="groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-120b" TTS_PROVIDER=local \
exec .venv/bin/uvicorn app.server:app --port 8767
