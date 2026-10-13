#!/usr/bin/env bash
# Silero VAD v5 (ONNX, ~2 MB)
set -e
mkdir -p models
curl -sL -o models/silero_vad.onnx https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx
echo "models/silero_vad.onnx ready"
