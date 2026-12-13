#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Per-layer tap bisect (docs/HARDWARE.md, "Per-layer tap bisect").

Compares a probe dump taken with `--taps all --tap-layers all` against the
reference capture's per-layer residuals of the same case (`resid.<case>`,
layers 0..50, every position; the lens cases of the v1 capture hold them).
Prints the relative L2 per layer (all rows, and the last row), the first layer
above the 5e-2 gate and the first step change by 10x or more.

    python3 -I tools/bisect_taps.py --reference REF_DIR --device probe.safetensors \
        [--case lens-eiffel] [--report bisect.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

GATE = 5e-2


def rel_l2(a, b) -> float:
    import torch
    a, b = a.double(), b.double()
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-30))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--case", default=None)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    from safetensors.torch import load_file
    ref_path = args.reference / "capture.safetensors" if args.reference.is_dir() else args.reference
    ref, dev = load_file(str(ref_path)), load_file(str(args.device))
    cases = [args.case] if args.case else sorted(k.split(".", 1)[1] for k in dev if k.startswith("taps."))
    report = {"schema": "muse_glimmer.tap-bisect.v1", "gate": GATE, "cases": {}}
    for case in cases:
        if f"resid.{case}" not in ref:
            print(f"{case}: the capture has no resid.{case} (only the lens cases hold every layer)")
            continue
        r = ref[f"resid.{case}"].float()  # [51, T, H]
        d = dev[f"taps.{case}"].float()  # [layers, rows, H]
        layers = dev["tap_layers"].tolist() if "tap_layers" in dev else list(range(d.shape[0]))
        if d.shape[1] != r.shape[1]:
            print(f"{case}: device rows {d.shape[1]} != reference positions {r.shape[1]}; comparing the last row only")
        rows = []
        for i, layer in enumerate(layers):
            if layer >= r.shape[0]:
                continue
            last = rel_l2(d[i, -1], r[layer, -1])
            full = rel_l2(d[i], r[layer]) if d.shape[1] == r.shape[1] else None
            rows.append({"layer": int(layer), "rel_l2_all_rows": full, "rel_l2_last_row": last})
        first_over = next((x["layer"] for x in rows
                           if max(x["rel_l2_last_row"], x["rel_l2_all_rows"] or 0) > GATE), None)
        first_jump = None
        for a, b in zip(rows, rows[1:]):
            va = max(a["rel_l2_last_row"], a["rel_l2_all_rows"] or 0)
            vb = max(b["rel_l2_last_row"], b["rel_l2_all_rows"] or 0)
            if va > 0 and vb / va >= 10:
                first_jump = b["layer"]
                break
        report["cases"][case] = {"layers": rows, "first_layer_over_gate": first_over, "first_10x_jump": first_jump}
        print(f"case {case}: {r.shape[1]} positions; first layer over {GATE}: {first_over}; first 10x jump: {first_jump}")
        for x in rows:
            full = "-" if x["rel_l2_all_rows"] is None else "%.3e" % x["rel_l2_all_rows"]
            print("  layer %2d  all rows %s  last row %.3e" % (x["layer"], full, x["rel_l2_last_row"]))
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
