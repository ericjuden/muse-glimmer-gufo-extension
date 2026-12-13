#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""T5 against an FP32 oracle: the device error next to the BF16 reference's error.

T5 compares two BF16 runs (device and transformers on the CPU); both carry
rounding drift that grows with depth. This tool measures each against the FP32
run of the same inputs (tools/reference/capture_fp32_taps.py) and reports, per
case and captured layer, the relative L2 of

  e_ref  the v1 BF16 reference against FP32
  e_dev  the device against FP32

and their ratio. Gate T5-fp32 (the real-weights form of the tiny model's G1):
e_dev <= 2 x e_ref at every captured layer and for the last logits. With
--image-fp32 and --image-device the same is reported for the projected image
features (V2-fp32), separately from the T5 status.

    python3 -I tools/calibrate_t5.py --reference V1_DIR --fp32 FP32.safetensors \
        --device parity-dump.safetensors [--bisect probe-all-taps.safetensors] [--report out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FACTOR = 2.0
TAPS = (0, 13, 25, 37, 50, 51)


def rel_l2(a, b) -> float:
    import torch
    a, b = a.double(), b.double()
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-30))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fp32", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--bisect", type=Path)
    parser.add_argument("--image-fp32", type=Path, help="capture_fp32_taps.py --image output (V2 calibration)")
    parser.add_argument("--image-device", type=Path, help="raw float32 device features (gpu.vision dump)")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    from safetensors.torch import load_file
    ref = load_file(str(args.reference / "capture.safetensors" if args.reference.is_dir() else args.reference))
    f32 = load_file(str(args.fp32))
    dev = load_file(str(args.device))
    report = {"schema": "muse_glimmer.t5-fp32.v1", "factor": FACTOR, "chat": {}, "lens": {}}
    worst_ratio, worst_where, rows = 0.0, None, []
    chat = sorted(k.split(".", 1)[1] for k in f32 if k.startswith("taps_fp32."))
    for case in chat:
        entry = {}
        for i, layer in enumerate(TAPS):
            e_ref = rel_l2(ref["taps." + case][i], f32["taps_fp32." + case][i])
            e_dev = rel_l2(dev["taps." + case][i].float(), f32["taps_fp32." + case][i])
            entry["layer_%d" % layer] = {"e_ref": e_ref, "e_dev": e_dev, "ratio": e_dev / max(e_ref, 1e-30),
                                         "dev_vs_ref": rel_l2(dev["taps." + case][i].float(), ref["taps." + case][i])}
        e_ref = rel_l2(ref["logits_last." + case], f32["logits_last_fp32." + case])
        e_dev = rel_l2(dev["logits_last." + case].float(), f32["logits_last_fp32." + case])
        entry["logits_last"] = {"e_ref": e_ref, "e_dev": e_dev, "ratio": e_dev / max(e_ref, 1e-30)}
        for where, v in entry.items():
            if v["ratio"] > worst_ratio:
                worst_ratio, worst_where = v["ratio"], "%s %s" % (case, where)
        report["chat"][case] = entry
        rows.append((case, entry))
    if args.bisect:
        probe = load_file(str(args.bisect))
        for key in sorted(k for k in f32 if k.startswith("resid_fp32.")):
            case = key.split(".", 1)[1]
            if "taps." + case not in probe or "resid." + case not in ref:
                continue
            d = probe["taps." + case].float()
            layers = probe["tap_layers"].tolist() if "tap_layers" in probe else list(range(d.shape[0]))
            curve = []
            for i, layer in enumerate(layers):
                if layer >= f32[key].shape[0]:
                    continue
                e_ref = rel_l2(ref["resid." + case][layer], f32[key][layer])
                e_dev = rel_l2(d[i], f32[key][layer])
                curve.append({"layer": int(layer), "e_ref": e_ref, "e_dev": e_dev,
                              "ratio": e_dev / max(e_ref, 1e-30),
                              "dev_vs_ref": rel_l2(d[i], ref["resid." + case][layer])})
                if curve[-1]["ratio"] > worst_ratio:
                    worst_ratio, worst_where = curve[-1]["ratio"], "%s layer %d (all rows)" % (case, layer)
            report["lens"][case] = curve
    if args.image_fp32 and args.image_device:
        import numpy as np
        import torch
        f = load_file(str(args.image_fp32))["image_features_fp32.image"].float()
        d = torch.from_numpy(np.fromfile(str(args.image_device), dtype=np.float32).reshape(f.shape))
        r = ref["image_features.image"].float()
        e_ref, e_dev = rel_l2(r, f), rel_l2(d, f)
        report["image"] = {"e_ref": e_ref, "e_dev": e_dev, "ratio": e_dev / max(e_ref, 1e-30),
                           "dev_vs_ref": rel_l2(d, r), "status": "pass" if e_dev <= FACTOR * e_ref else "fail"}
        print("image features (V2-fp32): e_ref %.3e  e_dev %.3e  ratio %.2f  dev_vs_ref %.3e  %s"
              % (e_ref, e_dev, e_dev / max(e_ref, 1e-30), rel_l2(d, r), report["image"]["status"]))
    report["worst_ratio"] = worst_ratio
    report["worst_at"] = worst_where
    report["status"] = "pass" if worst_ratio <= FACTOR else "fail"
    for case, entry in rows:
        print(case)
        for where, v in entry.items():
            print("  %-12s e_ref %.3e  e_dev %.3e  ratio %.2f" % (where, v["e_ref"], v["e_dev"], v["ratio"]))
    for case, curve in report["lens"].items():
        print(case, "(every layer, every position)")
        for v in curve:
            print("  layer %2d  e_ref %.3e  e_dev %.3e  ratio %.2f  dev_vs_ref %.3e"
                  % (v["layer"], v["e_ref"], v["e_dev"], v["ratio"], v["dev_vs_ref"]))
    print("T5-fp32 %s: worst ratio %.2f at %s (gate %.1f)" % (report["status"], worst_ratio, worst_where, FACTOR))
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
