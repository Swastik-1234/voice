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


def _load(src: Path):
    cfg = json.loads((src / "adapter_config.json").read_text())
    scale = cfg.get("lora_alpha", cfg["r"]) / cfg["r"]
    w = load_file(str(src / "adapter_model.safetensors"))
    mods = {}
    for k, v in w.items():
        m = re.match(r"base_model\.model\.(model\.layers\.(\d+)\.(.+))\.lora_([AB])\.weight$", k)
        if m:
            mods.setdefault(m.group(1), {})[m.group(4)] = v.astype("float32")
    return mods, cfg["r"], scale


def convert(srcs: list[Path], dst: Path):
    """One adapter, or several STACKED (e.g. SFT then DPO-on-top-of-SFT). Stacking is exact:
    s1*B1*A1 + s2*B2*A2 = [s1*B1, s2*B2] @ [A1; A2]  -> a single LoRA of rank r1+r2 with scale 1."""
    import numpy as np
    loaded = [_load(s) for s in srcs]
    out, layers, keys, rank = {}, set(), set(), sum(r for _, r, _ in loaded)
    for path in loaded[0][0]:
        A = np.concatenate([mods[path]["A"] for mods, _, _ in loaded], axis=0)                  # (R, in)
        B = np.concatenate([mods[path]["B"] * s for mods, _, s in loaded], axis=1)              # (out, R)
        out[f"{path}.lora_a"] = mx.array(A.T)
        out[f"{path}.lora_b"] = mx.array(B.T)
        m = re.match(r"model\.layers\.(\d+)\.(.+)$", path)
        layers.add(int(m.group(1)))
        keys.add(m.group(2))
    dst.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dst / "adapters.safetensors"), out)
    (dst / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": max(layers) + 1,
        "lora_parameters": {"rank": rank, "scale": 1.0, "dropout": 0.0, "keys": sorted(keys)},
    }, indent=2))
    print(f"{len(srcs)} adapter(s) -> rank {rank} | {len(out)} tensors | layers {max(layers) + 1} | modules {sorted(keys)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("srcs", type=Path, nargs="+", help="PEFT adapter dir(s), applied in order")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    convert(a.srcs, a.out)
