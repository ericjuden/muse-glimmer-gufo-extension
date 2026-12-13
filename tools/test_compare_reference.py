#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Self-test of the L-T2 and L-T3 rules of compare_reference.py on synthetic captures.

  python3 -I tools/test_compare_reference.py     (needs torch and safetensors)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_reference as cr  # noqa: E402


def capture(top1, margin, greedy, greedy_margin):
    out = {}
    for case in ("short", "toolcall"):
        out[f"greedy.{case}"] = torch.tensor(greedy, dtype=torch.int64)
        out[f"greedy_margin.{case}"] = torch.tensor(greedy_margin, dtype=torch.float32)
        out[f"top1.{case}"] = torch.tensor(top1, dtype=torch.int64)
        out[f"margin.{case}"] = torch.tensor(margin, dtype=torch.float32)
    return out


def run(ref, dev, gates=("L-T2", "L-T3")):
    report = {}
    cr.llama_gates(ref, dev, gates, lambda g, s, **d: report.__setitem__(g, {"status": s, **d}))
    return report


def main():
    top1 = list(range(100))
    margin = [2.0] * 100
    greedy = list(range(40))
    gmargin = [2.0] * 40
    ref = capture(top1, margin, greedy, gmargin)
    # identical to itself
    r = run(ref, dict(ref))
    assert r["L-T2"]["status"] == "pass" and r["L-T3"]["status"] == "pass", r
    # a confident position that differs fails L-T2
    dev = dict(ref)
    t = ref["top1.short"].clone()
    t[5] += 1
    dev["top1.short"] = t
    assert run(ref, dev)["L-T2"]["status"] == "fail"
    # the same difference at a margin below 1.0 passes (99 of 100 positions >= 97%)
    ref2 = dict(ref)
    m = ref["margin.short"].clone()
    m[5] = 0.3
    ref2["margin.short"] = m
    assert run(ref2, dev)["L-T2"]["status"] == "pass"
    # below 97% overall fails even with low margins
    t = ref["top1.short"].clone()
    m = ref["margin.short"].clone()
    t[:10] += 1
    m[:10] = 0.1
    dev3, ref3 = dict(ref), dict(ref)
    dev3["top1.short"], ref3["margin.short"] = t, m
    rep = run(ref3, dev3)["L-T2"]
    assert rep["status"] == "fail" and rep["agreement_all"] < cr.LT2_ALL, rep
    # L-T3: a difference at margin >= 0.5 fails, below passes, after 32 tokens is ignored
    for margin_there, want in ((2.0, "fail"), (0.3, "pass")):
        g = ref["greedy_margin.toolcall"].clone()
        g[7] = margin_there
        refx, devx = dict(ref), dict(ref)
        refx["greedy_margin.toolcall"] = g
        d = ref["greedy.toolcall"].clone()
        d[7] += 100
        devx["greedy.toolcall"] = d
        assert run(refx, devx)["L-T3"]["status"] == want, (margin_there, want)
    devy = dict(ref)
    d = ref["greedy.short"].clone()
    d[35] += 1
    devy["greedy.short"] = d
    assert run(ref, devy)["L-T3"]["status"] == "pass"
    # fewer than two prompts: not run
    one = {k: v for k, v in ref.items() if not k.endswith(".toolcall")}
    assert run(one, one)["L-T3"]["status"] == "not run"
    print("compare_reference L-T2/L-T3 self-test: ok")


if __name__ == "__main__":
    main()
