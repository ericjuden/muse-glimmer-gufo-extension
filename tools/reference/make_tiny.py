#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tiny random Muse-Glimmer model and its transformers captures: the no-weights
oracle of the CPU reference (tests/reference_tiny_test.cpp).

  python3 -I tools/reference/make_tiny.py --out tests/fixtures/tiny

Structure follows gemmascope-gufo-extension c4443ed tools/reference/tiny_gemma3.py
(MIT, same author). Specification: transformers 5.17.0 modeling_muse_glimmer.py.

Text config: hidden 48, 4 heads x head_dim 8, 2 KV heads, MLP 96, 8 layers
[sliding, sliding, sliding, full] x 2, layer_rope_theta [theta,theta,theta,0] x 2,
sliding window 8, vocab 256; eps values, qk_scale_factor, output_multiplier and
softcap as in the real model. Every parameter is randomised (norm weights and
attention gates included) so that no term of the graph is a no-op; the scales
are chosen so that every term of the graph moves the outputs well above the
test tolerance (post-norm inputs are small so that eps 1e-8 vs 1e-5 matters,
logits are large so that the softcap is in its nonlinear range).

Each parameter is drawn from a generator seeded by (SEED, parameter name), so
the text weights do not depend on the vision config.

Writes into --out:
  model/config.json, model/model.safetensors   BF16, save_pretrained
  capture_fp32.safetensors   the BF16-rounded model cast to float32
  capture_bf16.safetensors   the same model run in bfloat16
with, per case in {short (12 tokens), window (24 tokens)}:
  ids.<case>      int64  [T]
  taps.<case>     [layers][T][H]  output of decoder layer l (= hidden_states[l+1])
  logits.<case>   [T][V]          after head, multiplier and softcap
  greedy.<case>   int64  [8]      8 greedy tokens after the prompt (full recompute)
and in capture_fp32 only: mask.window uint8 [24][24] = the sliding-window
mask as create_sliding_window_causal_mask builds it (1 = visible, row = query).
"""
import argparse
import json
import platform
import zlib
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

SEED = 20261213
CASES = {"short": 12, "window": 24}
GREEDY_NEW = 8
VOCAB = 256


def make_config():
    text = dict(
        vocab_size=VOCAB, hidden_size=48, intermediate_size=96, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        hidden_activation="silu", max_position_embeddings=256, sliding_window=8,
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        rms_norm_eps=1e-5, post_norm_eps=1e-8, qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404, final_logit_softcapping=20.0,
        pad_token_id=None, bos_token_id=0, eos_token_id=1, tie_word_embeddings=False,
        attention_bias=False, attention_dropout=0.0, use_cache=True)
    vision = dict(
        patch_size=14, pos_emb_height=4, pos_emb_width=4, num_attention_heads=2,
        num_hidden_layers=2, hidden_size=16, intermediate_size=32, merge_size=2,
        patch_temporal=2, max_position_embeddings=16)
    return MuseGlimmerConfig(
        text_config=text, vision_config=vision, image_token_id=250, video_token_id=251,
        out_hidden_size=64, projector_hidden_size=32, tie_word_embeddings=False)


def init_parameters(model):
    with torch.no_grad():
        for name, p in model.named_parameters():
            g = torch.Generator().manual_seed(SEED ^ zlib.crc32(name.encode()))
            if "language_model" not in name and name != "lm_head.weight":
                if p.dim() >= 2:
                    p.copy_(torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5)
                else:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.1)
                continue
            if name == "lm_head.weight":
                # Large logits (about 50): the softcap is in its nonlinear range.
                p.copy_(torch.randn(p.shape, generator=g) * 8.0)
            elif "embed_tokens" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 3.0)
            elif name == "model.language_model.norm.weight":
                p.copy_(0.5 + torch.rand(p.shape, generator=g))
            elif name.endswith("layernorm.weight"):
                # centered norms compute (1 + w)
                p.copy_(torch.rand(p.shape, generator=g) - 0.5)
            elif name.endswith(("o_proj.weight", "down_proj.weight")):
                # small inputs to the post norms, so eps 1e-8 vs 1e-5 is visible
                p.copy_(torch.randn(p.shape, generator=g) * 0.03 / p.shape[1] ** 0.5)
            else:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5)


def capture(model, ids_by_case, dtype):
    """Run the model on every case; taps via forward hooks on each decoder layer."""
    out = {}
    layers = model.model.language_model.layers
    for case, ids in ids_by_case.items():
        taps = []
        hooks = [layer.register_forward_hook(
            lambda m, a, o: taps.append((o[0] if isinstance(o, tuple) else o)[0].detach()))
            for layer in layers]
        with torch.no_grad():
            logits = model(input_ids=ids[None], use_cache=False).logits[0]
        for h in hooks:
            h.remove()
        assert len(taps) == len(layers)
        cur = ids.clone()
        margins = []
        for _ in range(GREEDY_NEW):
            with torch.no_grad():
                lg = model(input_ids=cur[None], use_cache=False).logits[0, -1].float()
            top = torch.topk(lg, 2)
            margins.append((top.values[0] - top.values[1]).item())
            cur = torch.cat([cur, top.indices[:1]])
        out[f"ids.{case}"] = ids.to(torch.int64).contiguous()
        out[f"taps.{case}"] = torch.stack(taps).to(dtype).contiguous()
        out[f"logits.{case}"] = logits.to(dtype).contiguous()
        out[f"greedy.{case}"] = cur[len(ids):].to(torch.int64).contiguous()
        out[f"_margin.{case}"] = min(margins)
    return out


def sliding_mask(model):
    from transformers.masking_utils import create_sliding_window_causal_mask
    cfg = model.config.text_config
    n = CASES["window"]
    embeds = torch.zeros(1, n, cfg.hidden_size)
    mask = create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=embeds, attention_mask=None, past_key_values=None,
        position_ids=torch.arange(n)[None])
    if mask is None:
        raise SystemExit("mask builder returned None")
    mask = mask[0, 0]
    visible = (mask if mask.dtype == torch.bool else mask == 0).to(torch.uint8)
    return visible.contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "model").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    config = make_config()
    model = MuseGlimmerForConditionalGeneration(config)
    init_parameters(model)
    model.to(torch.bfloat16).save_pretrained(out / "model", safe_serialization=True)
    for extra in ("generation_config.json",):
        (out / "model" / extra).unlink(missing_ok=True)

    gen = torch.Generator().manual_seed(SEED)
    ids_by_case = {case: torch.randint(2, 240, (n,), generator=gen)
                   for case, n in CASES.items()}

    results = {}
    for tag, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        m = MuseGlimmerForConditionalGeneration.from_pretrained(
            out / "model", local_files_only=True, dtype=dtype, attn_implementation="eager")
        m.eval()
        cap = capture(m, ids_by_case, dtype)
        margins = {k: cap.pop(k) for k in list(cap) if k.startswith("_margin")}
        if tag == "fp32":
            cap["mask.window"] = sliding_mask(m)
        save_file(cap, str(out / f"capture_{tag}.safetensors"))
        results[tag] = margins
    print(json.dumps({"min_greedy_margin": results, "torch": torch.__version__,
                      "transformers": transformers.__version__,
                      "python": platform.python_version()}, indent=1))


if __name__ == "__main__":
    main()
