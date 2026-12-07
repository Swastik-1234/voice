#!/usr/bin/env bash
# Deploy to one Linux VM (Ubuntu 22.04/24.04, x86-64 or ARM) in Mumbai:  deploy/deploy.sh ubuntu@1.2.3.4 [domain]
#
# What it does, each step idempotent (safe to re-run for every update):
#   1. installs Docker on the VM if it is missing, and opens ports 80/443 in the VM's own firewall
#   2. copies the code (app, web, deploy, the two models the server loads, small reference data) — never call
#      recordings, the local database or training data
#   3. copies .env to the VM over SSH (chmod 600): the keys go only to your own server
#   4. builds and starts app + backup voice + Caddy (HTTPS from Let's Encrypt), then checks the health endpoint
# The domain defaults to <ip-with-dashes>.sslip.io, which needs no DNS setup. The cloud provider's own firewall
# (security group / security list) must also allow TCP 80 and 443 from anywhere.
set -euo pipefail
cd "$(dirname "$0")/.."
TARGET="${1:?usage: deploy/deploy.sh user@host [domain]}"
HOST="${TARGET#*@}"
if [[ $HOST =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then DEFAULT_DOMAIN="${HOST//./-}.sslip.io"; else DEFAULT_DOMAIN="$HOST"; fi
DOMAIN="${2:-$DEFAULT_DOMAIN}"
DIR=voice-agent
KEY="${SSH_KEY:-$HOME/.ssh/voice_agent_ed25519}"
SSHO="-o StrictHostKeyChecking=accept-new"; [[ -f $KEY ]] && SSHO="$SSHO -i $KEY"
SSH="ssh $SSHO $TARGET"
[[ -f .env ]] || { echo "no .env here: the server needs its API keys"; exit 1; }
grep -q '^ACCESS_CODE=.\+' .env || { echo "set ACCESS_CODE in .env first: the console will be on the public internet"; exit 1; }

echo "== 1/4 docker + firewall on $HOST"
$SSH 'set -e
  if ! command -v docker >/dev/null; then
    sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io docker-compose-v2 rsync
    sudo usermod -aG docker "$USER"
  fi
  command -v rsync >/dev/null || sudo apt-get install -y -qq rsync
  if command -v ufw >/dev/null && sudo ufw status | grep -q active; then sudo ufw allow 80/tcp; sudo ufw allow 443/tcp; fi
  # Oracle Cloud images ship iptables rules that reject everything but SSH
  for p in 80 443; do sudo iptables -C INPUT -p tcp --dport $p -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 5 -p tcp --dport $p -j ACCEPT; done
  command -v netfilter-persistent >/dev/null && sudo netfilter-persistent save >/dev/null 2>&1 || true
  mkdir -p '"$DIR"

echo "== 2/4 code"
rsync -az --delete --exclude '__pycache__' --exclude '*.pyc' \
  --include 'app/***' --include 'web/***' --include 'deploy/***' --include 'Dockerfile' --include '.dockerignore' \
  --include 'requirements.txt' --include 'models/' --include 'models/silero_vad.onnx' --include 'models/turn_detector_v4.joblib' \
  --include 'data/' --include 'data/gym/***' --include 'data/asr/' --include 'data/asr/real/' --include 'data/asr/real/results.json' \
  --exclude '*' -e "ssh $SSHO" ./ "$TARGET:$DIR/"

echo "== 3/4 secrets"
$SSH "umask 077; cat > $DIR/.env" < .env

echo "== 4/4 build + start (first build takes a few minutes: the backup voice image is ~1.5 GB)"
$SSH "cd $DIR && sudo DOMAIN=$DOMAIN docker compose -f deploy/compose.yml up -d --build --remove-orphans && sudo docker image prune -f >/dev/null"
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w '%{http_code}' "https://$DOMAIN/" || true)
  [[ $code == 200 ]] && break; sleep 5
done
echo
if [[ ${code:-} == 200 ]]; then
  echo "LIVE: https://$DOMAIN"
  echo "Exotel Voicebot URL: https://$DOMAIN/exotel/voicebot?mode=trainer&scenario=sunil_angry"
else
  echo "not reachable over HTTPS yet (got ${code:-nothing}). Check the provider firewall allows 80/443, then:"
  echo "  ssh $TARGET 'cd $DIR && sudo docker compose -f deploy/compose.yml logs --tail 50'"
  exit 1
fi
