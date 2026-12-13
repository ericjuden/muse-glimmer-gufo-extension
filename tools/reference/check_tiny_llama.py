#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Informational cross-check of the tiny fixture against a real llama.cpp run.

  python3 -I tools/reference/check_tiny_llama.py --llama-capture BIN/llama_capture \
      --fixture tests/fixtures/tiny --out OUT [--report report.json]

Runs llama.cpp b11719 (CPU build, tools/reference/llama_capture.cpp of package
q4/ref) on tiny_q4.gguf with the capture's ids and compares the last-position
residuals of every layer, the last-position logits and the greedy ids with the
FP32 oracle (tiny_q4_capture.safetensors). llama.cpp quantizes the activations
of K-quant matmuls to Q8_K and keeps K/V in f16, so its numbers are close to
the oracle but not equal; the report is information, not a gate. A wrong graph
term (an eps, a norm weight, RoPE layout) moves the numbers by orders of
magnitude more (see the negative controls of muse_glimmer.gguf_reference_tiny).
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-capture", required=True)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    fx, out = Path(args.fixture), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = load_file(fx / "tiny_q4_capture.safetensors")
    cases = [c.split(".", 1)[1] for c in cap if c.startswith("ids.")]
    cmd = [args.llama_capture, "--model", str(fx / "tiny_q4.gguf"), "--output", str(out / "llama.safetensors"),
           "--meta", str(out / "llama.json"), "--taps", "0,1,2,3,4,5,6,7", "--greedy", "8", "--threads", "4"]
    for c in cases:
        ids = out / f"{c}.i32"
        cap[f"ids.{c}"].astype("<i4").tofile(ids)
        cmd += ["--case", f"{c}={ids}"]
    subprocess.run(cmd, check=True)
    ll = load_file(out / "llama.safetensors")
    report = {}
    for c in cases:
        T = cap[f"ids.{c}"].shape[0]
        taps = cap[f"taps.{c}"]  # [layers][T][H]
        got = ll[f"taps.{c}"]    # [K][H] last position
        report[c] = {
            "tap_last_rel_l2_per_layer": [rel_l2(got[l], taps[l, T - 1]) for l in range(taps.shape[0])],
            "logits_last_rel_l2": rel_l2(ll[f"logits_last.{c}"], cap[f"logits.{c}"][T - 1]),
            "greedy_llama": ll[f"greedy.{c}"].tolist(),
            "greedy_oracle": cap[f"greedy.{c}"].tolist(),
            "top1_agree_positions": float(np.mean(ll[f"top1.{c}"] == cap[f"logits.{c}"].argmax(-1))),
        }
    print(json.dumps(report, indent=1))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
