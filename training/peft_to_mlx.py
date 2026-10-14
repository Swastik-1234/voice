"""Convert a PEFT LoRA adapter (trained with Unsloth/QLoRA on Kaggle) into an MLX-LM adapter, so it can be served
on a Mac on top of the 4-bit MLX base model, without downloading or merging full-precision weights.

PEFT:  y = W x + (alpha / r) * B (A x)          A: (r, in), B: (out, r)
MLX:   y = W x + scale * (x @ lora_a) @ lora_b    lora_a: (in, r), lora_b: (r, out)
=> lora_a = A^T, lora_b = B^T, scale = alpha / r

    python -m training.peft_to_mlx models/adapters/asha-sft-lora models/asha-sft-mlx-adapter
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mlx.core as mx
from safetensors.numpy import load_file


def convert(src: Path, dst: Path):
    cfg = json.loads((src / "adapter_config.json").read_text())
    r, alpha = cfg["r"], cfg.get("lora_alpha", cfg["r"])
    w = load_file(str(src / "adapter_model.safetensors"))
    out, layers, keys = {}, set(), set()
    for k, v in w.items():
        m = re.match(r"base_model\.model\.(model\.layers\.(\d+)\.(.+))\.lora_([AB])\.weight$", k)
        if not m:
            continue
        path, layer, module, ab = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        layers.add(layer)
        keys.add(module)
        out[f"{path}.lora_{ab.lower()}"] = mx.array(v.T.astype("float32"))
    dst.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dst / "adapters.safetensors"), out)
    n_layers = max(layers) + 1
    (dst / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": n_layers,
        "lora_parameters": {"rank": r, "scale": alpha / r, "dropout": 0.0, "keys": sorted(keys)},
    }, indent=2))
    print(f"converted {len(out)} tensors | layers {n_layers} | modules {sorted(keys)} | scale {alpha / r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    a = ap.parse_args()
    convert(a.src, a.dst)
