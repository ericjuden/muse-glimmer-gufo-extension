#!/usr/bin/env python3
# Tiny random Muse-Glimmer vision fixture and its torch captures, for
# muse_glimmer.vision_reference_tiny (FP32 CPU reference) and the tiny part of
# muse_glimmer.gpu.vision (device). Own work (MIT). CPU only, offline, seeded.
#
#   python3 -I tools/reference/make_tiny_vision.py --out tests/fixtures/tiny
#
# Writes into --out:
#   vision_config.json               geometry for the C++ tests and the
#                                    transformers config dicts used
#   vision_model.safetensors         BF16 weights under the official names
#   vision_capture_fp32.safetensors  model.float(), eager attention: every stage
#   vision_capture_bf16.safetensors  model.to(bfloat16): tower and features
# Stage tensors per case <c>: pixel_values.<c> [N][patch_dim], grid.<c> [3],
# embeddings.<c>, ln_pre.<c> [N][H], layers.<c> [L][N][H] (raster order),
# tower.<c> [N/4][4H], adapter.<c>, projection.<c>, features.<c>.
import argparse
import hashlib
import json
import os

import torch
import transformers
from safetensors.torch import save_file
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModel
from transformers.vision_utils import get_vision_window_index

SEED = 20261213
TEXT = dict(hidden_size=48, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, intermediate_size=96, vocab_size=256, sliding_window=8,
            max_position_embeddings=128, rms_norm_eps=1e-5)
VISION = dict(hidden_size=32, num_attention_heads=2, intermediate_size=48, num_hidden_layers=5,
              patch_size=2, patch_temporal=2, merge_size=2, pos_emb_height=4, pos_emb_width=4,
              max_position_embeddings=16, layer_norm_eps=1e-5, hidden_act="gelu",
              rope_parameters={"rope_theta": 10000.0, "rope_type": "default"})
TOP = dict(out_hidden_size=128, projector_hidden_size=64, projector_hidden_act="gelu",
           image_token_id=200092, video_token_id=200091)
CASES = {"window": (10, 6), "small": (2, 4), "square": (8, 8)}


def build():
    config = MuseGlimmerConfig(text_config=dict(TEXT), vision_config=dict(VISION), **TOP)
    model = MuseGlimmerModel(config)
    try:
        model.set_attn_implementation("eager")
    except Exception:  # older API
        config._attn_implementation = "eager"
    assert model.vision_tower.config._attn_implementation == "eager", \
        model.vision_tower.config._attn_implementation
    return config, model


def randomize(model):
    gen = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            if not (name.startswith("vision_") or name.startswith("vision_projection")):
                continue
            if name.endswith("norm1.weight") or name.endswith("norm2.weight") or \
                    name.endswith("ln_pre.weight") or name.endswith("ln_post.weight"):
                value = 1.0 + 0.2 * torch.randn(p.shape, generator=gen)
            elif name.endswith(".bias"):
                value = 0.1 * torch.randn(p.shape, generator=gen)
            elif "position_embedding_table" in name:
                value = 0.5 * torch.randn(p.shape, generator=gen)
            else:
                value = torch.randn(p.shape, generator=gen) / (p.shape[-1] ** 0.5)
            # BF16 values held in FP32, so both captures see the same weights.
            p.copy_(value.to(torch.bfloat16).to(torch.float32))


def pixels(grid_h, grid_w, patch, temporal, salt):
    gen = torch.Generator().manual_seed(SEED + salt)
    count = grid_h * grid_w
    base = torch.randint(0, 256, (count, 3 * patch * patch), generator=gen).float()
    base = (base - 127.5) / 127.5
    return base.repeat(1, temporal).contiguous()  # [t][c][y][x], copies equal


def bf16_twin(config, model):
    """The model as from_pretrained(dtype=bfloat16) builds it: parameters in
    BF16, computed buffers (the RoPE inv_freq) in FP32. model.to(bfloat16)
    would round inv_freq too, which the real checkpoint does not do."""
    try:
        twin = MuseGlimmerModel._from_config(config, dtype=torch.bfloat16)
    except TypeError:
        twin = MuseGlimmerModel._from_config(config, torch_dtype=torch.bfloat16)
    twin.load_state_dict({k: v.to(torch.bfloat16) for k, v in model.state_dict().items()})
    try:
        twin.set_attn_implementation("eager")
    except Exception:
        pass
    assert twin.vision_tower.config._attn_implementation == "eager"
    twin.eval()
    return twin


def capture(model, pixel_values, grid, dtype):
    tower = model.vision_tower
    stages = {}
    hooks = [
        tower.patch_embedder.register_forward_hook(lambda m, i, o: stages.__setitem__("embeddings", o)),
        tower.ln_pre.register_forward_hook(lambda m, i, o: stages.__setitem__("ln_pre", o)),
        model.vision_adapter.register_forward_hook(lambda m, i, o: stages.__setitem__("adapter", o)),
        model.vision_projection.register_forward_hook(lambda m, i, o: stages.__setitem__("projection", o)),
    ]
    layer_outputs = []
    for layer in tower.layers:
        hooks.append(layer.register_forward_hook(lambda m, i, o: layer_outputs.append(o)))
    with torch.no_grad():
        out = model.get_image_features(pixel_values.to(dtype), grid)
        tower_out = tower(pixel_values=pixel_values.to(dtype), grid_thw=grid).last_hidden_state
    for h in hooks:
        h.remove()
    layer_outputs = layer_outputs[:len(tower.layers)]  # first call only
    window_index, _ = get_vision_window_index(grid, spatial_merge_size=1,
                                              window_size=tower.window_size,
                                              patch_size=tower.patch_size)
    inverse = torch.argsort(window_index)
    result = {k: v.float().contiguous() for k, v in stages.items()}
    result["layers"] = torch.stack([o[inverse] for o in layer_outputs]).float().contiguous()
    result["tower"] = tower_out.float().contiguous()
    result["features"] = torch.cat(out.pooler_output, 0).float().contiguous()
    return result


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    config, model = build()
    randomize(model)
    model.eval()
    vc = model.vision_tower.config
    print("vision rope_parameters after load:", vc.rope_parameters)
    print("layer_types:", vc.layer_types)
    twin = bf16_twin(config, model)
    inv_freq_dtype = str(twin.vision_tower.rotary_emb.inv_freq.dtype)
    print("bf16 twin: patch_embedding", twin.vision_tower.patch_embedder.patch_embedding.weight.dtype,
          "inv_freq", inv_freq_dtype, "attn", twin.vision_tower.config._attn_implementation)

    weights = {"model." + k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()
               if k.startswith("vision_tower.") or k.startswith("vision_adapter.")
               or k.startswith("vision_projection.")}
    model_path = os.path.join(args.out, "vision_model.safetensors")
    save_file(weights, model_path)

    fp32, bf16 = {}, {}
    for salt, (name, (gh, gw)) in enumerate(CASES.items()):
        pv = pixels(gh, gw, VISION["patch_size"], VISION["patch_temporal"], salt)
        grid = torch.tensor([[1, gh, gw]])
        stages = capture(model, pv, grid, torch.float32)
        fp32[f"pixel_values.{name}"] = pv
        fp32[f"grid.{name}"] = grid[0].to(torch.int64)
        for key, value in stages.items():
            fp32[f"{key}.{name}"] = value
        low = capture(twin, pv, grid, torch.bfloat16)
        bf16[f"tower.{name}"] = low["tower"]
        bf16[f"features.{name}"] = low["features"]
        print(name, gh, gw, {k: tuple(v.shape) for k, v in stages.items()})

    # Two images packed in one call equal the separate calls (the device and
    # the reference encode one image at a time).
    a, b = "window", "small"
    packed = torch.cat([fp32[f"pixel_values.{a}"], fp32[f"pixel_values.{b}"]])
    grids = torch.stack([fp32[f"grid.{a}"], fp32[f"grid.{b}"]])
    with torch.no_grad():
        both = torch.cat(model.get_image_features(packed, grids).pooler_output, 0)
    separate = torch.cat([fp32[f"features.{a}"], fp32[f"features.{b}"]])
    packed_diff = (both - separate).abs().max().item()
    print("packed vs separate max abs diff:", packed_diff)
    assert packed_diff < 1e-4

    save_file(fp32, os.path.join(args.out, "vision_capture_fp32.safetensors"))
    save_file(bf16, os.path.join(args.out, "vision_capture_bf16.safetensors"))
    geometry = {
        "layers": VISION["num_hidden_layers"], "hidden": VISION["hidden_size"],
        "heads": VISION["num_attention_heads"], "mlp": VISION["intermediate_size"],
        "patch": VISION["patch_size"], "temporal_patch": VISION["patch_temporal"],
        "merge": VISION["merge_size"], "pos_side": VISION["pos_emb_height"],
        "out_hidden": TOP["out_hidden_size"], "projector": TOP["projector_hidden_size"],
        "text_hidden": TEXT["hidden_size"], "layer_norm_eps": VISION["layer_norm_eps"],
        "rope_theta": VISION["rope_parameters"]["rope_theta"],
        "feature_norm_eps": TEXT["rms_norm_eps"],
        "full_layer": [t == "full_attention" for t in vc.layer_types],
    }
    meta = {
        "geometry": geometry,
        "cases": {k: list(v) for k, v in CASES.items()},
        "seed": SEED,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "attention": "eager",
        "bf16_capture": "parameters BF16, RoPE inv_freq " + inv_freq_dtype + " (as from_pretrained)",
        "packed_vs_separate_max_abs": packed_diff,
        "transformers_config": {"text": TEXT, "vision": VISION, "top": TOP},
    }
    with open(os.path.join(args.out, "vision_config.json"), "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")
    for file in ("vision_config.json", "vision_model.safetensors",
                 "vision_capture_fp32.safetensors", "vision_capture_bf16.safetensors"):
        path = os.path.join(args.out, file)
        print(f"{file} {os.path.getsize(path)} {sha(path)}")


if __name__ == "__main__":
    main()
