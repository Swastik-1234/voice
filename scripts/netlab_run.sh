#!/usr/bin/env bash
# Transport lab: the same call over WebSocket and WebRTC under the same injected network trouble (caller's link only,
# both directions). Writes data/netlab/results.jsonl.   N=3 scripts/netlab_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
C="docker compose -f deploy/netlab/compose.yml"
# every exec gets </dev/null: otherwise it swallows the condition list the while-loop reads from stdin
N="${N:-3}"
OUT=data/netlab/results.jsonl
mkdir -p data/netlab; : > "$OUT"
$C up -d --build >/dev/null
for i in $(seq 1 60); do $C exec -T client python -c "import httpx;httpx.get('http://172.30.0.10:7860/')" >/dev/null 2>&1 && break; sleep 2; done
$C exec -T tc-client true; $C exec -T tc-app true; $C exec -T tc-livekit true
for i in $(seq 1 30); do $C exec -T tc-client sh -c 'command -v tc' >/dev/null 2>&1 && $C exec -T tc-app sh -c 'command -v tc' >/dev/null 2>&1 && $C exec -T tc-livekit sh -c 'command -v tc' >/dev/null 2>&1 && break; sleep 2; done

impair() {   # NETEM="" = clean; otherwise applied caller -> servers and servers -> caller (that link only)
  for svc in tc-client tc-app tc-livekit; do $C exec -T "$svc" sh -c "tc qdisc del dev eth0 root 2>/dev/null; true" </dev/null; done
  [[ -z "${NETEM:-}" ]] && return 0
  for svc in tc-client tc-app tc-livekit; do
    $C exec -T "$svc" sh -c "tc qdisc add dev eth0 root handle 1: prio && tc qdisc add dev eth0 parent 1:3 handle 30: netem $NETEM" </dev/null
  done
  $C exec -T tc-client sh -c "tc filter add dev eth0 parent 1:0 protocol ip prio 3 u32 match ip dst 172.30.0.10/32 flowid 1:3 && tc filter add dev eth0 parent 1:0 protocol ip prio 3 u32 match ip dst 172.30.0.11/32 flowid 1:3" </dev/null
  $C exec -T tc-app sh -c "tc filter add dev eth0 parent 1:0 protocol ip prio 3 u32 match ip dst 172.30.0.20/32 flowid 1:3" </dev/null
  $C exec -T tc-livekit sh -c "tc filter add dev eth0 parent 1:0 protocol ip prio 3 u32 match ip dst 172.30.0.20/32 flowid 1:3" </dev/null
}

while IFS='|' read -r name NETEM; do
  echo "== $name: ${NETEM:-no impairment}"
  impair
  for t in ${TRANSPORTS:-websocket webrtc webrtc-prewarm}; do
    $C exec -T client python scripts/netlab_measure.py --transport "$t" --n "$N" 2>/dev/null </dev/null | grep '^{' | \
      python3 -c "import sys,json; [print(json.dumps({**json.loads(l), 'condition': '$name', 'netem': '$NETEM'})) for l in sys.stdin]" | tee -a "$OUT" || echo "  ($t: no result)"
  done
done <<'CONDS'
clean|
loss 3% + jitter 80±30 ms|delay 80ms 30ms loss 3%
loss 8% + jitter 150±50 ms|delay 150ms 50ms loss 8%
CONDS
NETEM="" impair
echo "saved $OUT"
