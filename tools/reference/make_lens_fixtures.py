#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tiny Jacobian-lens fixtures written by torch.save, and the python readout that
checks the CPU reference lens path (tests/lens_*_test.cpp).

  python3 -I tools/reference/make_lens_fixtures.py \
      --tiny tests/fixtures/tiny --out tests/fixtures/lens

Needs the compute host reference environment (torch, safetensors, numpy): torch.save writes
the same container format as the real eyes-ml lens file (zip, stored entries,
data.pkl pickle protocol 2, one fp16 storage per matrix).

Writes into --out:
  lens_dict.pt       {"J": {0: T0 .. 6: T6}, "n_prompts": 5, "source_layers":
                      [0..6], "d_model": 48}: the layout of the real file
  lens_stacked.pt    the same values with "J" as one (7, 48, 48) tensor
  neg_proto4.pt      torch.save(pickle_protocol=4): opcodes the reader refuses
  neg_global.pt      data.pkl names os.system instead of torch.HalfStorage
  neg_float.pt       data.pkl names torch.FloatStorage (not binary16)
  golden_readout.json  per case and source layer: the lens read-out of the tiny
                      model's captured residuals (float64 numpy), top-10 ids and
                      probabilities at three positions, and the model's own
                      top-10 from the anchor layer's residual

The read-out is prob = softmax(softcap(multiplier * lm_head(norm(J_l h_l)))),
norm = weighted RMS norm (plain * weight, eps rms_norm_eps), softcap = 20 *
tanh(x / 20): the card's formula with c = output_multiplier.
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

D = 48
LAYERS = 8
SOURCES = list(range(LAYERS - 1))
N_PROMPTS = 5
TOPK = 10
SEED = 20261214


def make_j():
    out = {}
    for layer in SOURCES:
        g = torch.Generator().manual_seed(SEED + layer)
        noise = torch.randn(D, D, generator=g) * (0.35 / D**0.5 * 3.0)
        m = torch.eye(D) * (0.8 + 0.02 * layer) + noise
        out[layer] = m.to(torch.float16).contiguous()
    return out


def rewrite(src: Path, dst: Path, edit):
    """Copy a torch zip, applying edit(name, bytes) -> bytes to every entry."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zout:
        for info in zin.infolist():
            zout.writestr(info.filename, edit(info.filename, zin.read(info)))


def softmax_top(logits, k):
    z = logits - logits.max()
    p = np.exp(z)
    p /= p.sum()
    order = sorted(range(len(p)), key=lambda i: (-p[i], i))[:k]
    return [{"id": int(i), "prob": float(p[i])} for i in order]


def head(model, mult, softcap, eps, x):
    w = model["norm"].astype(np.float64)
    x = x.astype(np.float64)
    y = x / np.sqrt(np.mean(x * x) + eps) * w
    z = model["head"].astype(np.float64) @ y * mult
    return softcap * np.tanh(z / softcap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tiny, out = Path(a.tiny), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    j = make_j()
    meta = {"n_prompts": N_PROMPTS, "source_layers": SOURCES, "d_model": D}
    torch.save({"J": j, **meta}, out / "lens_dict.pt")
    torch.save({"J": torch.stack([j[l] for l in SOURCES]), **meta}, out / "lens_stacked.pt")
    torch.save({"J": j, **meta}, out / "neg_proto4.pt", pickle_protocol=4)

    def swap(old, new):
        def edit(name, data):
            if name.endswith("/data.pkl"):
                assert old in data, old
                return data.replace(old, new)
            return data
        return edit

    rewrite(out / "lens_dict.pt", out / "neg_global.pt", swap(b"torch\nHalfStorage\n", b"os\nsystem\n"))
    rewrite(out / "lens_dict.pt", out / "neg_float.pt", swap(b"HalfStorage", b"FloatStorage"))

    with safe_open(str(tiny / "model" / "model.safetensors"), "pt") as f:
        model = {
            "head": f.get_tensor("lm_head.weight").float().numpy(),
            "norm": f.get_tensor("model.language_model.norm.weight").float().numpy(),
        }
    cfg = json.loads((tiny / "model" / "config.json").read_text())["text_config"]
    mult = cfg["output_multiplier"]
    softcap = cfg["final_logit_softcapping"]
    eps = cfg["rms_norm_eps"]

    cap = safe_open(str(tiny / "capture_fp32.safetensors"), "np")
    golden = {"d_model": D, "top_k": TOPK, "anchor_layer": LAYERS - 1, "cases": {}}
    for case in ("short", "window"):
        taps = cap.get_tensor(f"taps.{case}").astype(np.float64)  # [L][T][H]
        ids = cap.get_tensor(f"ids.{case}").tolist()
        t = len(ids)
        positions = sorted({0, t // 2, t - 1})
        entry = {"ids": ids, "positions": positions, "readout": [], "model_top": []}
        for pos in positions:
            entry["model_top"].append(
                {"position": pos,
                 "top": softmax_top(head(model, mult, softcap, eps, taps[LAYERS - 1][pos]), TOPK)})
        for layer in SOURCES:
            jl = j[layer].float().numpy().astype(np.float64)
            for pos in positions:
                y = jl @ taps[layer][pos]
                entry["readout"].append(
                    {"layer": layer, "position": pos,
                     "top": softmax_top(head(model, mult, softcap, eps, y), TOPK)})
        golden["cases"][case] = entry
    (out / "golden_readout.json").write_text(json.dumps(golden, indent=1) + "\n")
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
