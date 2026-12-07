#!/usr/bin/env bash
# Local LiveKit for WebRTC calls: generates a key pair once (deploy/livekit/keys.env, gitignored), starts the server,
# and prints the environment the app needs. Then restart the app with:   set -a; . deploy/livekit/keys.env; set +a
set -euo pipefail
cd "$(dirname "$0")/.."
K=deploy/livekit/keys.env
if [[ ! -f $K ]]; then
  umask 077
  printf 'LIVEKIT_URL=ws://localhost:7880\nLIVEKIT_API_KEY=asha_%s\nLIVEKIT_API_SECRET=%s\n' \
    "$(python3 -c 'import secrets;print(secrets.token_hex(6))')" "$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" > "$K"
fi
set -a; . "$K"; set +a
docker compose -f deploy/livekit/compose.yml up -d
echo "LiveKit is up on ws://localhost:7880 (UDP 7882, TCP fallback 7881). Keys: $K"
