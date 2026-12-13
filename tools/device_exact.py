#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Device residuals against the exact CPU run, layer by layer, for any of the three files (0.4.0).

    python3 -I tools/device_exact.py --exact DIR/exact.safetensors --device DUMP [--report out.json]

--exact  tools/reference/exact_layers.cpp output for the same file and ids (resid.<case> [52][T][6656])
--device muse_glimmer_q4_probe --taps all --tap-layers all dump (taps.<case> [52][T][6656])

Prints, per layer, the relative L2 distance device-to-exact over the last position and over all
positions (worst over cases), and the rule G of tools/bisect_layers.py: device-to-exact at most 1e-3 at
every layer and on both row sets means the device computes the exact graph of this file. This is the
device half of the bisect without the llama.cpp all-layer capture (which exists for the Q4 file only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bisect_layers import GATE_DEVICE_EXACT, read_safetensors, rel  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exact", type=Path, required=True)
    p.add_argument("--device", type=Path, required=True)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    exact = {k[len("resid."):]: v for k, v in read_safetensors(a.exact).items() if k.startswith("resid.")}
    device = {k[len("taps."):]: v for k, v in read_safetensors(a.device).items() if k.startswith("taps.")}
    cases = sorted(c for c in exact if c in device)
    if not cases:
        print("no case in both files")
        return 2
    n = min(exact[cases[0]].shape[0], device[cases[0]].shape[0])
    last, every = [], []
    for l in range(n):
        last.append(max(rel(device[c][l, -1], exact[c][l, -1]) for c in cases))
        every.append(max(rel(device[c][l], exact[c][l]) for c in cases))
    print("device to exact, relative L2, worst over cases (%s)" % ", ".join(cases))
    print("layer  last position   all positions")
    for l in range(n):
        print("%5d  %.3e       %.3e" % (l, last[l], every[l]))
    worst = max(max(last), max(every))
    good = worst <= GATE_DEVICE_EXACT
    text = ("G holds: device-to-exact at most 1e-3 at every layer (worst %.2e at layer %d)"
            % (worst, max(range(n), key=lambda i: max(last[i], every[i])))) if good else (
            "G fails: device-to-exact %.2e, first over 1e-3 at layer %d"
            % (worst, next(i for i in range(n) if max(last[i], every[i]) > GATE_DEVICE_EXACT)))
    print("RULE G: " + text)
    if a.report:
        a.report.write_text(json.dumps({"cases": cases, "layers": n, "worst_last": last, "worst_all": every,
                                        "worst": worst, "g_holds": good, "text": text}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
