#!/usr/bin/env python3
"""Numerical tables for the HIP engine's CPU and GPU tests (own work, MIT).

Writes tests/fixtures/engine_tables.safetensors from CPU torch and the
transformers muse_glimmer code, offline and without model weights:

- softcap, silu, sigmoid: the BF16 result for every BF16 input bit pattern
  (index = input bits), computed with exactly the torch operations of
  modeling_muse_glimmer.py (the four softcap steps of
  MuseGlimmerForConditionalGeneration.forward; ACT2FN["silu"]; torch.sigmoid
  as the attention gate uses it).
- rope.*: inverse frequencies and BF16 cos/sin from
  MuseGlimmerTextRotaryEmbedding for head_dim 128 (the model) and 8 (the tiny
  test model), theta from the config, at sampled positions.
- round.*: FP32 -> BF16 casts; rsqrt.*: torch.rsqrt and torch.pow(x, -0.5).

Usage: capture_engine_tables.py --config tests/fixtures/config.json \
           --out tests/fixtures/engine_tables.safetensors
"""

import argparse
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from transformers.activations import ACT2FN
from transformers.models.muse_glimmer import modeling_muse_glimmer as mm

POSITIONS = [0, 1, 2, 3, 7, 8, 9, 100, 1000, 2047, 2048, 2049, 4095, 8191,
             8192, 16383, 16384, 32767]


def all_bf16():
    bits = np.arange(65536, dtype=np.uint16).view(np.int16)
    return torch.from_numpy(bits.copy()).view(torch.bfloat16)


def bits(tensor):
    return tensor.contiguous().view(torch.int16)


def rope(theta, head_dim):
    config = SimpleNamespace(
        max_position_embeddings=131072,
        rope_parameters={"rope_type": "default", "rope_theta": theta},
        head_dim=head_dim,
        hidden_size=head_dim,
        num_attention_heads=1,
    )
    module = mm.MuseGlimmerTextRotaryEmbedding(config)
    positions = torch.tensor([POSITIONS], dtype=torch.long)
    probe = torch.zeros(1, len(POSITIONS), head_dim, dtype=torch.bfloat16)
    cos, sin = module(probe, positions)
    half = head_dim // 2
    assert torch.equal(cos[0, :, :half], cos[0, :, half:])
    assert torch.equal(sin[0, :, :half], sin[0, :, half:])
    return (module.inv_freq.float().contiguous(),
            bits(cos[0, :, :half]), bits(sin[0, :, :half]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with open(args.config, encoding="utf-8") as handle:
        text = json.load(handle)["text_config"]
    multiplier = text["output_multiplier"]
    cap = text["final_logit_softcapping"]
    theta = text["rope_parameters"]["rope_theta"]

    x = all_bf16()
    tensors = {}
    # The four steps, verbatim in order and type, from the model's forward.
    logits = x
    logits = logits * multiplier
    logits = logits / cap
    logits = torch.tanh(logits)
    logits = logits * cap
    tensors["softcap"] = bits(logits)
    tensors["silu"] = bits(ACT2FN[text["hidden_activation"]](x))
    tensors["sigmoid"] = bits(torch.sigmoid(x))

    for dim in (128, 8):
        inverse, cos, sin = rope(theta, dim)
        tensors[f"rope.inv_freq.{dim}"] = inverse
        tensors[f"rope.cos.{dim}"] = cos
        tensors[f"rope.sin.{dim}"] = sin
    tensors["rope.positions"] = torch.tensor(POSITIONS, dtype=torch.int64)

    generator = torch.Generator().manual_seed(20261213)
    values = torch.randn(8192, generator=generator, dtype=torch.float32)
    values = values * torch.exp2(torch.randint(-20, 20, (8192,),
                                               generator=generator).float())
    # Exact BF16 ties (round half to even) and specials.
    ties = (torch.randint(0, 1 << 15, (1024,), generator=generator)
            .to(torch.int32) << 16 | 0x8000).view(torch.float32)
    special = torch.tensor([0.0, -0.0, 1.0, -1.0, 3.4e38, -3.4e38, 1e-40,
                            float("inf"), float("-inf")], dtype=torch.float32)
    values = torch.cat([values, ties, special]).contiguous()
    tensors["round.input"] = values
    tensors["round.output"] = bits(values.to(torch.bfloat16))

    positive = torch.rand(4096, generator=generator, dtype=torch.float32)
    positive = (positive * torch.exp2(torch.randint(-30, 30, (4096,),
                                                    generator=generator)
                                      .float()) + 1e-8).contiguous()
    tensors["rsqrt.input"] = positive
    tensors["rsqrt.output"] = torch.rsqrt(positive).contiguous()
    tensors["pow_half.output"] = torch.pow(positive, -0.5).contiguous()

    with open(mm.__file__, "rb") as handle:
        source_sha = hashlib.sha256(handle.read()).hexdigest()
    metadata = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "modeling_muse_glimmer_sha256": source_sha,
        "output_multiplier": repr(multiplier),
        "final_logit_softcapping": repr(cap),
        "rope_theta": repr(theta),
        "hidden_activation": text["hidden_activation"],
    }
    save_file(tensors, args.out, metadata=metadata)
    print(json.dumps(metadata, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
