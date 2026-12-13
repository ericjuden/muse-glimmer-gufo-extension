#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Score a device dump against the v1 reference capture (plan section 1 gates).

  python3 -I compare_reference.py --reference DIR_OR_capture.safetensors \\
      --device dump.safetensors [--report report.json] [--gates T2,T3,T5,V1,V2,V3,L1]
      [--drift-vs v1 --v1 DIR_OR_capture.safetensors]

Muse quantization round 2 (llama.cpp captures q4v1, q5v1, q6v1 of the same file as the device run):
  L-T2  teacher-forced top-1 equal at 100% of positions where llama.cpp's margin is >= 1.0 and at >= 97% of
        all positions (cases pooled; the cases the dump holds)
  L-T3  greedy ids, the first 32 per prompt: a prompt passes when identical, or when the first difference
        is at a position where llama.cpp's own margin is < 0.5; every measured prompt must pass, and at
        least 2 prompts must be measured (`short` and `toolcall` first; all 8 when captured)
  Cases are those present in both the capture and the dump. `--gates L-T2,L-T3`.

Against the llama.cpp capture "q4v1" the same gates carry the plan's names Q-T1, Q-T2, Q-T3, Q-T5
(accepted as aliases of T1, T2, T3, T5: `--gates Q-T2,Q-T3,Q-T5`). The thresholds are the same numbers.
Q-T5 compares the last-position residual at the layers q4v1 captured (taps.<case> rows, layers 1, 13, 25,
37, 49, 51 of capture.json) with the dump's rows of the same layers; it is "not run" when the reference or
the dump has no taps.

The device dump uses the capture's tensor names (ids/top1/logits_last/taps/
greedy.<chat case>; pixel_values.image, image_features.image, greedy.image;
lens_top10_ids/lens_top10_probs.<lens case>). A gate whose tensors the dump
lacks is reported "not run" and never counts as passed. Exit 0 only when every
requested gate ran and passed; 2 when the requested gates passed but some did
not run; 1 on a failure.

Gates (thresholds fixed in the plan before any result):
  T1  ids equal (when the dump carries ids.<case>)
  T2  teacher-forced top-1 equal at >= 99% of positions whose reference margin
      is >= 1.0 (all chat cases pooled), and last-position logits relative L2
      <= 5e-2 on every case
  T3  greedy ids identical on >= 6 of 8 prompts; every differing prompt first
      differs where the reference margin is < 0.5
  T5  residual relative L2 <= 5e-2 at every captured layer of every case
  V1  pixel values: max abs diff <= 2e-2 and mean abs diff <= 2e-3
  V2  image features relative L2 <= 5e-2
  V3  16 greedy image ids identical, or the first difference at margin < 0.5
  L1  lens top-1 agreement >= 95% over (layer, position) cells and mean abs
      difference of the top-1 probability <= 0.02
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

T2_AGREE, T2_MARGIN, REL_L2 = 0.99, 1.0, 5e-2
T3_MIN_IDENTICAL, T3_MARGIN = 6, 0.5
V1_MAX, V1_MEAN = 2e-2, 2e-3
L1_AGREE, L1_PROB = 0.95, 0.02
LT2_ALL, LT2_CONFIDENT = 0.97, 1.0
LT3_TOKENS, LT3_MARGIN, LT3_MIN_PROMPTS = 32, 0.5, 2
ALL = ("T1", "T2", "T3", "T5", "V1", "V2", "V3", "L1")
LLAMA_GATES = ("L-T2", "L-T3")
ALIASES = {"Q-" + g: g for g in ("T1", "T2", "T3", "T5")}


def normalize_gates(text):
    return [ALIASES.get(g, g) for g in text.split(",") if g]


def shared_cases(ref, dev, kinds):
    """Chat cases present in the capture and in the dump for every tensor kind in `kinds`."""
    return [c for c in cases_of(ref, "greedy") if c != "image"
            and all(f"{k}.{c}" in ref and f"{k}.{c}" in dev for k in kinds)]


def llama_gates(ref, dev, gates, put):
    import torch
    if "L-T2" in gates:
        cs = shared_cases(ref, dev, ("top1",))
        cs = [c for c in cs if f"margin.{c}" in ref]
        if not cs:
            put("L-T2", "not run", reason="no case has top1 in the dump and top1/margin in the capture")
        else:
            conf = conf_same = pos = pos_same = 0
            per_case = {}
            for c in cs:
                same = ref[f"top1.{c}"].to(torch.int64) == dev[f"top1.{c}"].to(torch.int64)
                keep = ref[f"margin.{c}"] >= LT2_CONFIDENT
                conf += int(keep.sum())
                conf_same += int(same[keep].sum())
                pos += same.numel()
                pos_same += int(same.sum())
                per_case[c] = {"positions": same.numel(), "agree": int(same.sum()),
                               "confident": int(keep.sum()), "confident_agree": int(same[keep].sum())}
            all_frac = pos_same / max(pos, 1)
            ok = conf_same == conf and all_frac >= LT2_ALL
            put("L-T2", "pass" if ok else "fail", agreement_all=all_frac, positions=pos,
                confident_positions=conf, confident_agree=conf_same, per_case=per_case)
    if "L-T3" in gates:
        cs = shared_cases(ref, dev, ("greedy",))
        if len(cs) < LT3_MIN_PROMPTS:
            put("L-T3", "not run", reason="fewer than %d prompts in both the capture and the dump" % LT3_MIN_PROMPTS)
        else:
            results, passed = {}, True
            for c in cs:
                r = ref[f"greedy.{c}"].to(torch.int64)[:LT3_TOKENS]
                d = dev[f"greedy.{c}"].to(torch.int64)[:LT3_TOKENS]
                if torch.equal(r, d[: len(r)]) and len(d) >= len(r):
                    results[c] = {"identical": True}
                    continue
                n = min(len(r), len(d))
                first = next((i for i in range(n) if r[i] != d[i]), n)
                margin = float(ref[f"greedy_margin.{c}"][first]) if first < len(r) and f"greedy_margin.{c}" in ref else None
                ok = margin is not None and margin < LT3_MARGIN
                results[c] = {"identical": False, "first_difference": first, "llama_margin_there": margin, "pass": ok}
                passed = passed and ok
            put("L-T3", "pass" if passed else "fail", prompts=len(cs), identical=sum(v["identical"] for v in results.values()),
                cases=results)


def drift(a, b, label):
    """Information only: agreement of capture `a` with BF16 capture `b` on the shared chat cases.

    top-1 agreement over all teacher-forced positions and over positions whose `b` margin is >= 1.0;
    greedy ids: identical count and the first difference of each differing case."""
    import torch
    cases = [c for c in cases_of(b, "greedy") if c != "image" and f"top1.{c}" in a and f"top1.{c}" in b
             and a[f"top1.{c}"].shape == b[f"top1.{c}"].shape]
    out = {"label": label, "status": "information", "cases": {}}
    pos = pos_same = conf = conf_same = identical = 0
    for c in cases:
        same = a[f"top1.{c}"].to(torch.int64) == b[f"top1.{c}"].to(torch.int64)
        keep = b[f"margin.{c}"] >= T2_MARGIN
        pos += same.numel()
        pos_same += int(same.sum())
        conf += int(keep.sum())
        conf_same += int(same[keep].sum())
        entry = {"top1_agree_all": float(same.float().mean()), "positions_margin_ge_1": int(keep.sum()),
                 "top1_agree_margin_ge_1": float(same[keep].float().mean()) if int(keep.sum()) else None}
        if f"greedy.{c}" in a and f"greedy.{c}" in b:
            ga, gb = a[f"greedy.{c}"].to(torch.int64), b[f"greedy.{c}"].to(torch.int64)
            n = min(len(ga), len(gb))
            first = next((i for i in range(n) if ga[i] != gb[i]), None)
            entry["greedy_identical"] = first is None and len(ga) >= len(gb)
            entry["greedy_first_difference"] = first
            identical += int(entry["greedy_identical"])
        out["cases"][c] = entry
    out["top1_agreement_all"] = pos_same / max(pos, 1)
    out["top1_agreement_margin_ge_1"] = conf_same / max(conf, 1) if conf else None
    out["greedy_identical_cases"] = identical
    out["of"] = len(cases)
    return out


def rel_l2(a, b) -> float:
    import torch
    a, b = a.double(), b.double()
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-30))


def cases_of(tensors, kind):
    return sorted(k.split(".", 1)[1] for k in tensors if k.startswith(kind + "."))


def score(ref, dev, gates):
    import torch
    report = {}
    chat = [c for c in cases_of(ref, "greedy") if c != "image"]

    def put(gate, status, **detail):
        report[gate] = {"status": status, **detail}

    def have(kind, cases):
        return all(f"{kind}.{c}" in dev for c in cases)

    llama_gates(ref, dev, gates, put)

    if "T1" in gates:
        cs = [c for c in chat + ["image"] if f"ids.{c}" in dev and f"ids.{c}" in ref]
        if not cs:
            put("T1", "not run", reason="dump has no ids.<case>")
        else:
            bad = [c for c in cs if not torch.equal(ref[f"ids.{c}"], dev[f"ids.{c}"].to(torch.int64))]
            put("T1", "fail" if bad else "pass", cases=len(cs), differing=bad)

    if "T2" in gates:
        if not (chat and have("top1", chat) and have("logits_last", chat)):
            put("T2", "not run", reason="dump lacks top1/logits_last for the chat cases")
        else:
            agree = total = 0
            per_case = {}
            worst = 0.0
            for c in chat:
                keep = ref[f"margin.{c}"] >= T2_MARGIN
                same = (ref[f"top1.{c}"] == dev[f"top1.{c}"].to(torch.int64))[keep]
                agree += int(same.sum())
                total += int(keep.sum())
                err = rel_l2(dev[f"logits_last.{c}"].float(), ref[f"logits_last.{c}"])
                worst = max(worst, err)
                per_case[c] = {"positions_margin_ge_1": int(keep.sum()), "agree": int(same.sum()), "logits_rel_l2": err}
            frac = agree / max(total, 1)
            if total == 0:
                put("T2", "not run", reason="no position has a reference margin >= %.1f" % T2_MARGIN)
            else:
                ok = frac >= T2_AGREE and worst <= REL_L2
                put("T2", "pass" if ok else "fail", agreement=frac, positions=total, worst_logits_rel_l2=worst, per_case=per_case)

    if "T3" in gates:
        if not (chat and have("greedy", chat)):
            put("T3", "not run", reason="dump lacks greedy ids")
        else:
            identical, differing = 0, {}
            for c in chat:
                r, d = ref[f"greedy.{c}"], dev[f"greedy.{c}"].to(torch.int64)
                if torch.equal(r, d[: len(r)]) and len(d) >= len(r):
                    identical += 1
                    continue
                n = min(len(r), len(d))
                first = next((i for i in range(n) if r[i] != d[i]), n)
                differing[c] = {"first_difference": first,
                                "reference_margin_there": float(ref[f"greedy_margin.{c}"][first]) if first < len(r) else None}
            late_ok = all(v["reference_margin_there"] is not None and v["reference_margin_there"] < T3_MARGIN for v in differing.values())
            put("T3", "pass" if identical >= T3_MIN_IDENTICAL and late_ok else "fail",
                identical=identical, of=len(chat), differing=differing)

    if "T5" in gates:
        if not (chat and all(f"taps.{c}" in ref for c in chat)):
            put("T5", "not run", reason="the reference has no taps (llama.cpp did not expose l_out-<n>)")
        elif not have("taps", chat):
            put("T5", "not run", reason="dump lacks taps")
        elif any(dev[f"taps.{c}"].shape != ref[f"taps.{c}"].shape for c in chat):
            put("T5", "not run", reason="tap row count or width differs from the reference (different layer set)")
        else:
            worst, per_case = 0.0, {}
            for c in chat:
                errs = [rel_l2(dev[f"taps.{c}"][i].float(), ref[f"taps.{c}"][i]) for i in range(ref[f"taps.{c}"].shape[0])]
                per_case[c] = errs
                worst = max(worst, max(errs))
            put("T5", "pass" if worst <= REL_L2 else "fail", worst_rel_l2=worst, per_case=per_case)

    img = "pixel_values.image" in ref
    if "V1" in gates:
        if not img or "pixel_values.image" not in dev:
            put("V1", "not run", reason="no image tensors in reference or dump")
        else:
            diff = (dev["pixel_values.image"].float() - ref["pixel_values.image"]).abs()
            ok = float(diff.max()) <= V1_MAX and float(diff.mean()) <= V1_MEAN
            put("V1", "pass" if ok else "fail", max_abs=float(diff.max()), mean_abs=float(diff.mean()))
    if "V2" in gates:
        if not img or "image_features.image" not in dev:
            put("V2", "not run", reason="no image features in reference or dump")
        else:
            err = rel_l2(dev["image_features.image"].float(), ref["image_features.image"])
            put("V2", "pass" if err <= REL_L2 else "fail", rel_l2=err)
    if "V3" in gates:
        if not img or "greedy.image" not in dev:
            put("V3", "not run", reason="no image greedy ids in reference or dump")
        else:
            r, d = ref["greedy.image"], dev["greedy.image"].to(torch.int64)
            if torch.equal(r, d[: len(r)]) and len(d) >= len(r):
                put("V3", "pass", identical=True)
            else:
                first = next((i for i in range(min(len(r), len(d))) if r[i] != d[i]), min(len(r), len(d)))
                m = float(ref["greedy_margin.image"][first]) if first < len(r) else None
                put("V3", "pass" if m is not None and m < T3_MARGIN else "fail", identical=False, first_difference=first, margin=m)

    if "L1" in gates:
        lens = [c for c in cases_of(ref, "lens_top10_ids")]
        if not lens or not all(f"lens_top10_ids.{c}" in dev and f"lens_top10_probs.{c}" in dev for c in lens):
            put("L1", "not run", reason="no lens tensors in reference or dump")
        else:
            cells = agree = 0
            prob_diff = 0.0
            for c in lens:
                ri, rp = ref[f"lens_top10_ids.{c}"], ref[f"lens_top10_probs.{c}"]
                di, dp = dev[f"lens_top10_ids.{c}"].to(torch.int64), dev[f"lens_top10_probs.{c}"].float()
                cells += ri[..., 0].numel()
                agree += int((ri[..., 0] == di[..., 0]).sum())
                prob_diff += float((rp[..., 0] - dp[..., 0]).abs().sum())
            frac, mean = agree / cells, prob_diff / cells
            put("L1", "pass" if frac >= L1_AGREE and mean <= L1_PROB else "fail", top1_agreement=frac, cells=cells, mean_abs_top1_prob_diff=mean)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--gates", default=",".join(ALL))
    parser.add_argument("--drift-vs", choices=["v1"], help="also report agreement with the BF16 capture v1 (information only)")
    parser.add_argument("--v1", type=Path, help="the v1 capture directory or capture.safetensors (with --drift-vs v1)")
    args = parser.parse_args()
    from safetensors.torch import load_file
    ref_path = args.reference / "capture.safetensors" if args.reference.is_dir() else args.reference
    ref, dev = load_file(str(ref_path)), load_file(str(args.device))
    gates = normalize_gates(args.gates)
    unknown = [g for g in gates if g not in ALL and g not in LLAMA_GATES]
    if unknown:
        sys.exit("unknown gates: %s" % unknown)
    report = score(ref, dev, gates)
    if args.drift_vs:
        if not args.v1:
            sys.exit("--drift-vs v1 needs --v1 DIR_OR_capture.safetensors")
        v1_path = args.v1 / "capture.safetensors" if args.v1.is_dir() else args.v1
        v1 = load_file(str(v1_path))
        report["drift_vs_v1"] = {"reference_vs_v1": drift(ref, v1, "reference capture against v1"),
                                 "device_vs_v1": drift(dev, v1, "device dump against v1")}
    text = json.dumps(report, indent=1)
    print(text)
    if args.report:
        args.report.write_text(text + "\n")
    states = [report[g]["status"] for g in gates]  # drift_vs_v1 is information and never counts
    sys.exit(1 if "fail" in states else (2 if "not run" in states else 0))


if __name__ == "__main__":
    main()
