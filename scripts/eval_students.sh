#!/usr/bin/env bash
# Paired end-to-end comparison of on-device students in the gym: same 20 scenarios (seed 101), same local
# caller + state tracker; only the talker's adapter changes. Usage: scripts/eval_students.sh base sft dpo
cd "$(dirname "$0")/.."
L="mlx:mlx-community/Qwen3-4B-Instruct-2507-4bit"
for cond in "$@"; do
  pkill -f "app.local_llm_server"; sleep 2
  case $cond in
    base) nohup .venv/bin/python -m app.local_llm_server --port 8081 > data/mlx_server.log 2>&1 & ;;
    *)    nohup .venv/bin/python -m app.local_llm_server --port 8081 --adapter models/asha-$cond-mlx-adapter > data/mlx_server.log 2>&1 & ;;
  esac
  for i in $(seq 1 60); do curl -s -m 2 localhost:8081/v1/models >/dev/null && break; sleep 3; done
  echo "=== $cond"
  .venv/bin/python -m gym.run --n 20 --noise 0.25 --concurrency 1 --seed 101 --tag "student-$cond" \
      --talker "$L" --caller "$L" --state "$L" > "data/gym/student-$cond.log" 2>&1
  grep -A14 '"full_qualification_rate"' "data/gym/student-$cond.log" | head -15
done
