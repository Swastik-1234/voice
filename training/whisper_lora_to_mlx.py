"""Bake our Whisper LoRA (PEFT, Hugging Face layer names) into MLX-Whisper weights (OpenAI layer names), so the
fine-tuned model runs on Apple Silicon for on-device STT. No full-precision download needed:
W_mlx_ft = W_mlx_base + (alpha / r) * B @ A   for every LoRA-targeted linear layer.

    python -m training.whisper_lora_to_mlx models/adapters/whisper-hinglish-lora models/whisper-hinglish-mlx
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from safetensors.numpy import load_file

BASE = "mlx-community/whisper-large-v3-turbo"
PROJ = {"q_proj": "query", "k_proj": "key", "v_proj": "value", "out_proj": "out"}


def hf_to_mlx(name: str) -> str | None:
    m = re.match(r"model\.(encoder|decoder)\.layers\.(\d+)\.(self_attn|encoder_attn)\.(\w+)$", name)
    if m:
        part, i, attn, proj = m.groups()
        return f"{part}.blocks.{i}.{'attn' if attn == 'self_attn' else 'cross_attn'}.{PROJ[proj]}.weight"
    m = re.match(r"model\.(encoder|decoder)\.layers\.(\d+)\.fc([12])$", name)
    if m:
        part, i, n = m.groups()
        return f"{part}.blocks.{i}.mlp{n}.weight"
    return None


def main(adapter: Path, out: Path):
    base = Path(snapshot_download(BASE))
    weights = dict(mx.load(str(base / "weights.safetensors")))
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = load_file(str(adapter / "adapter_model.safetensors"))
    pairs: dict[str, dict] = {}
    for k, v in lora.items():
        m = re.match(r"base_model\.model\.(.+)\.lora_([AB])\.weight$", k)
        if m:
            pairs.setdefault(m.group(1), {})[m.group(2)] = v.astype(np.float32)
    done = 0
    for hf_name, ab in pairs.items():
        key = hf_to_mlx(hf_name)
        if key is None or key not in weights:
            raise KeyError(f"no MLX weight for {hf_name} -> {key}")
        w = np.array(weights[key].astype(mx.float32))
        delta = scale * (ab["B"] @ ab["A"])
        assert delta.shape == w.shape, (key, delta.shape, w.shape)
        weights[key] = mx.array(w + delta).astype(mx.float16)
        done += 1
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "weights.safetensors"), weights)
    shutil.copy(base / "config.json", out / "config.json")
    print(f"applied {done} LoRA deltas (scale {scale}) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    main(a.adapter, a.out)
