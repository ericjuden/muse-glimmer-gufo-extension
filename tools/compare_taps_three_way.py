#!/usr/bin/env python3
"""Three-way residual distances for the quantized model (own work, MIT).

At the layers that the llama.cpp capture q4v1 (taps after layers 1, 13, 25,
37, 49, 51) and the transformers BF16 capture v1 (taps after layers 0, 13,
25, 37, 50, 51) share, compares the last-position residual of a device parity
dump (muse_glimmer.gpu.q4_parity, q4v1 tap set) with both: device against
BF16, llama.cpp against BF16, device against llama.cpp (relative L2). Both
captures hold the same prompt ids, so the rows are the same position.

    tools/compare_taps_three_way.py DEVICE_DUMP Q4V1_CAPTURE V1_CAPTURE > report.json

Gate Q-T5 restated (docs/QUALITY.md): the device's distance to BF16 is not
larger than llama.cpp's at the shared layers.
"""
import json
import sys

import torch
from safetensors.torch import load_file

Q4_LAYERS = [1, 13, 25, 37, 49, 51]
V1_LAYERS = [0, 13, 25, 37, 50, 51]
COMMON = [13, 25, 37, 51]


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def main():
    dev, q4, v1 = (load_file(p) for p in sys.argv[1:4])
    cases = {}
    for key in sorted(dev):
        if not key.startswith("taps."):
            continue
        c = key[5:]
        if f"taps.{c}" not in q4 or f"taps.{c}" not in v1:
            continue
        d, ref, bf = dev[key], q4[f"taps.{c}"], v1[f"taps.{c}"]
        if bf.dim() == 3:
            bf = bf[:, -1, :]
        cases[c] = {str(layer): {
            "device_vs_bf16": rel(d[Q4_LAYERS.index(layer)], bf[V1_LAYERS.index(layer)]),
            "llama_vs_bf16": rel(ref[Q4_LAYERS.index(layer)], bf[V1_LAYERS.index(layer)]),
            "device_vs_llama": rel(d[Q4_LAYERS.index(layer)], ref[Q4_LAYERS.index(layer)]),
        } for layer in COMMON}
    summary = {}
    for layer in COMMON:
        rows = [cases[c][str(layer)] for c in cases]
        mean = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        mean["ratio_device_to_llama"] = mean["device_vs_bf16"] / mean["llama_vs_bf16"]
        mean["device_closer"] = sum(r["device_vs_bf16"] < r["llama_vs_bf16"] for r in rows)
        mean["cases"] = len(rows)
        summary[str(layer)] = mean
    worst = max(s["ratio_device_to_llama"] for s in summary.values())
    print(json.dumps({"schema": "muse_glimmer.q4-taps-three-way.v1", "layers": COMMON,
                      "summary": summary, "worst_ratio": worst,
                      "restated_q_t5": "pass" if worst <= 1.0 else "fail",
                      "cases": cases}, indent=1))


if __name__ == "__main__":
    main()
