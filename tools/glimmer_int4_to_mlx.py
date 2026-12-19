"""Convert Meta's official Muse Glimmer 1.5 INT4 checkpoint to an MLX checkpoint without requantizing.

usage: python3 -I glimmer_int4_to_mlx.py <meta-models/Muse-Glimmer-1.5-30B-INT4 dir> <output dir> [--abliterate directions.safetensors [--edit-bits N]]

Meta ships the language model as quantization-aware-trained 4-bit codes (fractional_q4: w = (q + offset) * scale,
groups of 256) and the vision encoder as post-training int4 affine (groups of 32) and int8 symmetric (groups of 32),
laid out in packed_quant_config.json. MLX's affine format is w = q * scale + bias with the same nibble packing, so:

- language model: the packed bytes are reused as MLX uint32 words; each group of 256 becomes two groups of 128 with
  the same scale and bias = offset * scale (scales and biases in bfloat16, as the model runs in bfloat16; float16 scales make MLX run it in float16, which breaks its generation);
- vision int4 affine: bias = weight_min (bit-exact, as Meta's spec states);
- vision int8 symmetric: codes shifted by 128 and bias = -128 * scale (bit-exact).

With --abliterate, refusal directions r (a "direction" vector or a "directions" matrix, from tools/glimmer_abliterate.py)
are removed from everything that writes to the residual stream: each layer's o_proj and down_proj (their outputs pass a
centered RMSNorm with scale 1 + w before the residual add, so they are orthogonalized against (1 + w) * r) and the token
embeddings (normalized without a scale, so against r). Those modules are decoded exactly from Meta's codes, edited in
float32 and quantized with groups of 64 (--edit-bits, default 6: 8 bits removed no more refusals); every other module keeps Meta's codes.
"""
import json
import os
import shutil
import sys

import mlx.core as mx

src, dst = sys.argv[1], sys.argv[2]
directions = None
if "--abliterate" in sys.argv:
    saved = mx.load(sys.argv[sys.argv.index("--abliterate") + 1])
    directions = (saved["directions"] if "directions" in saved else saved["direction"][None]).astype(mx.float32)
EDIT_BITS = int(sys.argv[sys.argv.index("--edit-bits") + 1]) if "--edit-bits" in sys.argv else 6
EDIT_GROUP = 64
EDITED = (".self_attn.o_proj", ".mlp.down_proj", "model.language_model.embed_tokens")

layout = json.load(open(os.path.join(src, "packed_quant_config.json")))
assert layout["language_model"]["group_size"] == 256 and layout["language_model"]["packing_order"] == "low_nibble_even_col"
vision4 = layout["vision_encoder"]["int4_affine"]
vision8 = layout["vision_encoder"]["int8_symmetric"]
assert vision4["group_size"] == 32 and vision8["group_size"] == 32

VISION_PREFIXES = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.", "model.perception_emb_norm.")


def mlx_name(hf: str) -> str:
    """The key mlx-vlm's muse_glimmer sanitize() would produce for a Hugging Face key."""
    if hf.startswith("model.language_model."):
        return "language_model.model." + hf[len("model.language_model."):]
    if hf.startswith(VISION_PREFIXES):
        return hf[len("model."):]
    if hf.startswith("model.") or hf == "lm_head" or hf.startswith("lm_head."):
        return "language_model." + hf
    return hf


index = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
shards = sorted(set(index.values()))
post_norm = {}
if directions is not None:  # the post-norm scales
    for shard in shards:
        post_norm.update({k: v.astype(mx.float32) for k, v in mx.load(os.path.join(src, shard)).items()
                          if k.endswith(("post_attention_layernorm.weight", "post_feedforward_layernorm.weight"))})


def edit_basis(module: str):
    """Orthonormal columns spanning what a module's output must not contain, or None if the module is not edited."""
    if directions is None or not module.endswith(EDITED):
        return None
    if module.endswith(".self_attn.o_proj"):
        g = (1.0 + post_norm[module[: -len("self_attn.o_proj")] + "post_attention_layernorm.weight"]) * directions
    elif module.endswith(".mlp.down_proj"):
        g = (1.0 + post_norm[module[: -len("mlp.down_proj")] + "post_feedforward_layernorm.weight"]) * directions
    else:
        g = directions
    with mx.stream(mx.cpu):
        q, _ = mx.linalg.qr(g.T)
        mx.eval(q)
    return q
os.makedirs(dst, exist_ok=True)
quant_overrides = {}
out_map = {}
out_shard, out_tensors, out_bytes, n_out = None, {}, 0, 0
counts = {"lm_q4": 0, "vision_q4": 0, "vision_q8": 0, "edited": 0, "plain": 0}


def flush():
    global out_tensors, out_bytes, n_out
    if not out_tensors:
        return
    n_out += 1
    name = f"model-{n_out:05d}.safetensors"
    mx.save_safetensors(os.path.join(dst, name), out_tensors, metadata={"format": "mlx"})
    for k in out_tensors:
        out_map[k] = name
    out_tensors, out_bytes = {}, 0


def put(key, arr):
    global out_bytes
    mx.eval(arr)
    out_tensors[key] = arr
    out_bytes += arr.nbytes
    if out_bytes > 4_500_000_000:
        flush()


# A module's tensors can sit in different shards; safetensors load lazily, so map all of them.
w = {}
for shard in shards:
    w.update(mx.load(os.path.join(src, shard)))
modules = sorted({k[: -len(".weight_packed")] for k in w if k.endswith(".weight_packed")})
int8_modules = sorted({k[: -len(".weight_scale")] for k in w if k.endswith(".weight_scale") and f"{k[:-len('.weight_scale')]}.weight" in w and w[f"{k[:-len('.weight_scale')]}.weight"].dtype == mx.int8})
done = set()
for m in modules:
    out = mlx_name(m)
    packed = w[f"{m}.weight_packed"]
    scale = w[f"{m}.weight_scale"]
    done.update({f"{m}.weight_packed", f"{m}.weight_scale", f"{m}.weight_offset", f"{m}.weight_min"})
    if f"{m}.weight_offset" in w:  # language model, fractional_q4, groups of 256
        g = edit_basis(m)
        if g is not None:
            offset = w[f"{m}.weight_offset"].astype(mx.float32)
            codes = mx.stack([packed & 0x0F, packed >> 4], axis=-1).reshape(packed.shape[0], -1).astype(mx.float32)
            n, k = codes.shape
            full = ((codes.reshape(n, k // 256, 256) + offset[..., None]) * scale.astype(mx.float32)[..., None]).reshape(n, k)
            if m.endswith("embed_tokens"):  # rows live in the residual space
                full = full - (full @ g) @ g.T
            else:  # output rows live in the residual space
                full = full - g @ (g.T @ full)
            q, s, b = mx.quantize(full.astype(mx.bfloat16), group_size=EDIT_GROUP, bits=EDIT_BITS)
            put(f"{out}.weight", q); put(f"{out}.scales", s); put(f"{out}.biases", b)
            quant_overrides[out] = {"group_size": EDIT_GROUP, "bits": EDIT_BITS, "mode": "affine"}
            counts["edited"] += 1
            continue
        offset = w[f"{m}.weight_offset"]
        bias = (offset.astype(mx.float32) * scale.astype(mx.float32)).astype(mx.bfloat16)
        put(f"{out}.weight", packed.view(mx.uint32))
        put(f"{out}.scales", mx.repeat(scale.astype(mx.bfloat16), 2, axis=-1))
        put(f"{out}.biases", mx.repeat(bias, 2, axis=-1))
        counts["lm_q4"] += 1
    else:  # vision int4 affine, groups of 32
        put(f"{out}.weight", packed.view(mx.uint32))
        put(f"{out}.scales", scale.astype(mx.bfloat16))
        put(f"{out}.biases", w[f"{m}.weight_min"].astype(mx.bfloat16))
        quant_overrides[out] = {"group_size": 32, "bits": 4, "mode": "affine"}
        counts["vision_q4"] += 1
for m in int8_modules:  # vision int8 symmetric, groups of 32
    out = mlx_name(m)
    q8 = w[f"{m}.weight"]
    scale = w[f"{m}.weight_scale"].astype(mx.bfloat16)
    done.update({f"{m}.weight", f"{m}.weight_scale"})
    codes = (q8.astype(mx.int16) + 128).astype(mx.uint8)
    put(f"{out}.weight", codes.view(mx.uint32))
    put(f"{out}.scales", scale)
    put(f"{out}.biases", (scale.astype(mx.float32) * -128.0).astype(mx.bfloat16))
    quant_overrides[out] = {"group_size": 32, "bits": 8, "mode": "affine"}
    counts["vision_q8"] += 1
for k, v in w.items():
    if k in done or "rotary_emb.inv_freq" in k:
        continue
    put(mlx_name(k), v)
    counts["plain"] += 1
flush()

cfg = json.load(open(os.path.join(src, "config.json")))
cfg.pop("quantization_config", None)
cfg.get("text_config", {}).pop("quantization_config", None)
cfg["quantization"] = {"group_size": 128, "bits": 4, "mode": "affine", **quant_overrides}
cfg["quantization_config"] = cfg["quantization"]
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
json.dump({"metadata": {}, "weight_map": out_map}, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "processor_config.json", "LICENSE", "USAGE_POLICY.md"):
    if os.path.exists(os.path.join(src, f)):
        shutil.copy(os.path.join(src, f), os.path.join(dst, f))
print("converted:", counts, "shards:", n_out)
