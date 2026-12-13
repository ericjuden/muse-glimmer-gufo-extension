#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Self-test of compare_reference.py on a capture (the dry-run capture works).

  python3 -I selftest_compare.py CAPTURE_DIR

1. The capture scored against itself passes every gate it contains.
2. Each of these perturbations of a copy must make exactly the named gate fail:
   noise on taps (T5), a wrong last-position logit vector (T2), flipped top-1
   ids at confident positions (T2), changed greedy ids (T3), shifted pixel
   values (V1), noisy image features (V2), changed lens top-1 ids (L1).
"""
import importlib.util
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("compare_reference", HERE.parent / "compare_reference.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def main() -> None:
    ref = load_file(str(Path(sys.argv[1]) / "capture.safetensors"))
    gates = [g for g in compare.ALL if g != "T1"]
    base = compare.score(ref, ref, compare.ALL)
    bad = {g: r for g, r in base.items() if r["status"] not in ("pass", "not run")}
    assert not bad, f"self comparison fails: {bad}"
    ran = [g for g, r in base.items() if r["status"] == "pass"]
    print("self comparison passes:", ran)
    chat = [k.split(".", 1)[1] for k in ref if k.startswith("greedy.") and k != "greedy.image"]
    controls = []

    def perturb(name, gate, change):
        if base[gate]["status"] != "pass":
            controls.append((name, gate, "skipped: gate does not pass on the unperturbed capture (%s)" % base[gate]["status"]))
            return
        dev = {k: v.clone() for k, v in ref.items()}
        change(dev)
        status = compare.score(ref, dev, [gate])[gate]["status"]
        controls.append((name, gate, status))
        assert status == "fail", f"negative control {name} did not fail {gate}: {status}"

    g = torch.Generator().manual_seed(5)
    perturb("taps noise", "T5", lambda d: [d.__setitem__(f"taps.{c}", d[f"taps.{c}"] * 1.2 + torch.randn(d[f"taps.{c}"].shape, generator=g)) for c in chat])
    perturb("logits noise", "T2", lambda d: [d.__setitem__(f"logits_last.{c}", torch.randn(d[f"logits_last.{c}"].shape, generator=g)) for c in chat])
    perturb("top1 flipped", "T2", lambda d: [d.__setitem__(f"top1.{c}", (d[f"top1.{c}"] + 1) % 202048) for c in chat])
    perturb("greedy changed", "T3", lambda d: [d.__setitem__(f"greedy.{c}", d[f"greedy.{c}"] + 1) for c in chat])
    if "pixel_values.image" in ref:
        perturb("pixels shifted", "V1", lambda d: d.__setitem__("pixel_values.image", d["pixel_values.image"] + 0.05))
        perturb("features noise", "V2", lambda d: d.__setitem__("image_features.image", d["image_features.image"] + torch.randn(d["image_features.image"].shape, generator=g)))
    lens = [k for k in ref if k.startswith("lens_top10_ids.")]
    if lens:
        perturb("lens ids changed", "L1", lambda d: [d.__setitem__(k, d[k] + 1) for k in lens])
    print("negative controls failed as required:", controls)
    synthetic_t2()
    synthetic_q4()


def synthetic_t2() -> None:
    """T2 on a hand-made reference (the random dry-run model has no confident positions)."""
    g = torch.Generator().manual_seed(11)
    ref = {"greedy.a": torch.arange(4), "margin.a": torch.full((100,), 2.0), "top1.a": torch.arange(100),
           "logits_last.a": torch.randn(1000, generator=g)}
    same = compare.score(ref, ref, ["T2"])["T2"]
    assert same["status"] == "pass", same
    flipped = dict(ref)
    flipped["top1.a"] = ref["top1.a"].clone()
    flipped["top1.a"][:5] += 1  # 95% agreement < 99%
    assert compare.score(ref, flipped, ["T2"])["T2"]["status"] == "fail"
    noisy = dict(ref)
    noisy["logits_last.a"] = ref["logits_last.a"] + 0.5 * torch.randn(1000, generator=g)
    assert compare.score(ref, noisy, ["T2"])["T2"]["status"] == "fail"
    one_miss = dict(ref)
    one_miss["top1.a"] = ref["top1.a"].clone()
    one_miss["top1.a"][0] += 1  # 99% agreement passes
    assert compare.score(ref, one_miss, ["T2"])["T2"]["status"] == "pass"
    print("synthetic T2 controls ok")


if __name__ == "__main__":
    main()


def synthetic_q4() -> None:
    """Q-T aliases and the drift report on a hand-made q4v1-like reference and v1-like capture."""
    g = torch.Generator().manual_seed(21)
    T, H, V = 40, 16, 1000

    def make(top1, greedy):
        return {"ids.a": torch.arange(T), "top1.a": top1, "margin.a": torch.full((T,), 2.0),
                "logits_last.a": torch.randn(V, generator=g), "greedy.a": greedy, "greedy_margin.a": torch.full((8,), 3.0),
                "taps.a": torch.randn(6, H, generator=g)}

    ref = make(torch.arange(T), torch.arange(8))
    assert compare.normalize_gates("Q-T2,Q-T3,Q-T5") == ["T2", "T3", "T5"]
    rep = compare.score(ref, ref, compare.normalize_gates("Q-T2,Q-T3,Q-T5"))
    assert rep["T5"]["status"] == "pass", rep["T5"]
    shorter = {k: v for k, v in ref.items() if k != "taps.a"}
    assert compare.score(shorter, ref, ["T5"])["T5"]["status"] == "not run"
    v1 = make(ref["top1.a"].clone(), ref["greedy.a"].clone())
    v1["top1.a"][:4] += 1
    v1["greedy.a"][5] += 1
    d = compare.drift(ref, v1, "x")
    assert abs(d["top1_agreement_all"] - 36 / 40) < 1e-9 and d["cases"]["a"]["greedy_first_difference"] == 5, d
    print("synthetic Q-T aliases and drift ok")
