#!/usr/bin/env python3
"""Repack Meta's INT4 Muse Glimmer 1.5 drafter into an MLX 4-bit drafter, without requantizing.

Usage: glimmer_drafter_int4_to_mlx.py <meta-models/Muse-Glimmer-1.5-30B-INT4-assistant dir> <out dir>

Meta ships the DFlash-2 drafter as quantization-aware-trained 4-bit codes (fractional_q4:
w = (q + offset) * scale, groups of 256, two codes per uint8, low nibble = even column).
That is MLX affine 4-bit with bias = offset * scale; each group of 256 becomes two MLX groups
of 128 with the same scale and bias. The integer codes are copied unchanged. Scales and biases
are stored in bfloat16 so MLX keeps the drafter in bfloat16. Unquantized tensors (selector,
convolutions, norms) are copied as they are.
"""
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
layout = json.loads((src / "packed_quant_config.json").read_text())
assert layout["group_size"] == 256 and layout["packing_order"] == "low_nibble_even_col", layout
assert layout["code_range"] == [0, 15]

w = {}
for shard in sorted(src.glob("*.safetensors")):
    w.update(mx.load(str(shard)))

out = {}
for key, value in w.items():
    if key.endswith((".weight_scale", ".weight_offset")):
        continue
    if key.endswith(".weight_packed"):
        m = key[: -len(".weight_packed")]
        scale = w[f"{m}.weight_scale"].astype(mx.float32)
        bias = w[f"{m}.weight_offset"].astype(mx.float32) * scale
        out[f"{m}.weight"] = value.view(mx.uint32)
        out[f"{m}.scales"] = mx.repeat(scale.astype(mx.bfloat16), 2, axis=-1)
        out[f"{m}.biases"] = mx.repeat(bias.astype(mx.bfloat16), 2, axis=-1)
    else:
        out[key] = value

dst.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(dst / "model.safetensors"), out, metadata={"format": "mlx"})
cfg = json.loads((src / "config.json").read_text())
cfg.pop("quantization_config", None)
cfg["quantization"] = {"group_size": 128, "bits": 4, "mode": "affine"}
cfg["quantization_config"] = cfg["quantization"]
(dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
for name in ("LICENSE", "USAGE_POLICY.md", "README.md"):
    if (src / name).exists():
        shutil.copy(src / name, dst / name)
print(f"{sum(1 for k in out if k.endswith('.scales'))} matrices repacked, {len(out)} tensors -> {dst}")
