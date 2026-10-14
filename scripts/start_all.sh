#!/usr/bin/env bash
# Start everything: cloud agent (:8765), on-device agent (:8766), local LLM (:8081), local TTS (:8082).
# Logs go to data/*.log. Stop with: pkill -f "app.server|local_llm_server|local_tts_server"
cd "$(dirname "$0")/.."
mkdir -p data
pgrep -f "app.local_tts_server" >/dev/null || nohup .venv/bin/python -m app.local_tts_server --port 8082 > data/tts_server.log 2>&1 &
pgrep -f "app.local_llm_server" >/dev/null || nohup .venv/bin/python -m app.local_llm_server --port 8081 --adapter models/asha-sft-mlx-adapter > data/mlx_server.log 2>&1 &
pgrep -f "app.server:app --port 8765" >/dev/null || nohup .venv/bin/uvicorn app.server:app --port 8765 > data/server.log 2>&1 &
pgrep -f "app.server:app --port 8766" >/dev/null || PROFILE=offline nohup .venv/bin/uvicorn app.server:app --port 8766 > data/server_offline.log 2>&1 &
echo "waiting for services..."
for p in 8082/health 8081/v1/models 8765/ 8766/; do
  for i in $(seq 1 60); do curl -s -m 2 -o /dev/null "http://localhost:$p" && break; sleep 2; done
done
echo "Cloud agent:      http://localhost:8765"
echo "On-device agent:  http://localhost:8766"
