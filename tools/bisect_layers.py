#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Layer-by-layer bisect of the distance between the device engine and llama.cpp (package M6).

Three residual streams after each of the 52 layers, for the same prompt ids of the q4v1 capture:

  exact   tools/reference/exact_layers.cpp: the llama.cpp b11719 graph on the real UD-Q4_K_XL file,
          FP64 accumulation, one layer at a time (q4layers/exact.safetensors, resid.<case> [52][T][6656])
  llama   llama.cpp b11719 CPU, l_out of every layer (llama_capture --all-layers; q4layers/llama.safetensors)
  device  muse_glimmer_q4_probe --taps all (taps.<case> [52][T][6656]); optional until the hardware round

and the BF16 transformers capture v1 (taps at layers 0, 13, 25, 37, 50, 51, last position only).
Distances are relative L2, ||a - b|| / ||b|| with b the second name of the pair; "last" means the last
prompt position (what the Q-T5 gate and the earlier 0.247 used), "all" every position.

    python3 -I tools/bisect_layers.py --exact E --llama L [--device D] [--bf16 V1] [--replay R]
        [--prior-three-way docs/artifacts/q4-taps-three-way.json] [--rows last|all] [--report out.json]
    python3 -I tools/bisect_layers.py --selftest

One-layer replay (--replay, the device dump of `muse_glimmer_q4_probe --replay-in EXACT`): the device ran
layer L alone on the exact residual of layer L-1; the table shows its distance to the exact residual of
layer L, the local arithmetic error of one layer free of accumulated drift.

Verdict rule (fixed before any run, docs/QUALITY.md "Bisect"):
  G  device-to-exact <= 1e-3 at every layer (worst over cases and over both row sets)
  U  exact-to-llama growing: its value at layer 51 is at least 2x its value at layer 13 (mean over cases)
  S  exact-to-llama small: at most 5e-2 at every layer
  G and U       -> llama.cpp's CPU arithmetic (this engine agrees with the exact reference, llama.cpp does not)
  not G         -> this engine; the first layer whose device-to-exact exceeds 1e-3 is named
  G and not U (S) -> the earlier comparison was misaligned (both distances to the exact run are small)
  file          exact-to-BF16 >= 0.9 x llama-to-BF16, mean over the shared taps 13, 25, 37, 51 and cases
                -> the quantized file accounts for the distance to BF16
Without --device only the CPU half is printed: U, S and the file rule, and the exact reference's
distances beside the earlier device-to-llama numbers (--prior-three-way).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

GATE_DEVICE_EXACT = 1e-3
GROWTH_RATIO = 2.0
SMALL = 5e-2
FILE_RATIO = 0.9
BF16_LAYERS = [0, 13, 25, 37, 50, 51]
SHARED_BF16 = [13, 25, 37, 51]  # taps that the exact run, llama.cpp and BF16 all have (layer 51: before the final norm)
DTYPES = {"F32": np.float32, "I32": np.int32, "I64": np.int64, "F64": np.float64, "BF16": None}


def read_safetensors(path):
    """name -> numpy array (F32/I32/I64/F64; BF16 widened). Standard library and numpy only."""
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        buf = raw[base + a:base + b]
        if meta["dtype"] == "BF16":
            words = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
            arr = words.view(np.float32)
        elif meta["dtype"] in DTYPES:
            arr = np.frombuffer(buf, dtype=DTYPES[meta["dtype"]])
        else:
            continue
        out[name] = arr.reshape(meta["shape"])
    return out


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / (den if den > 0 else 1e-30))


def layer_distance(a, b, layer, rows):
    """a, b: [L][T][H]; relative L2 at one layer over the last position or all positions."""
    if rows == "last":
        return rel(a[layer, -1], b[layer, -1])
    return rel(a[layer], b[layer])


def curve(a, b, cases, layers, rows):
    """{case: [distance per layer]} for the pair (a, b)."""
    return {c: [layer_distance(a[c], b[c], l, rows) for l in layers] for c in cases}


def mean_over(curves, n):
    return [sum(v[i] for v in curves.values()) / len(curves) for i in range(n)]


def worst_over(curves, n):
    return [max(v[i] for v in curves.values()) for i in range(n)]


def load_streams(path, key, cases):
    t = read_safetensors(path)
    out = {}
    for c in cases:
        name = f"{key}.{c}"
        if name not in t:
            return None, t
        arr = t[name]
        if arr.ndim != 3:
            raise SystemExit(f"{path}: {name} is not [layers][T][H]")
        out[c] = arr
    return out, t


def verdict(report):
    """report: dict with 'cpu' and optional 'device' entries; returns (verdict text, details)."""
    n = report["layers"]
    e2l = report["exact_to_llama"]["mean"]
    growth = e2l[n - 1] / e2l[13] if e2l[13] > 0 else float("inf")
    growing = growth >= GROWTH_RATIO
    small = max(report["exact_to_llama"]["worst"]) <= SMALL
    detail = {"exact_to_llama_growth_51_over_13": growth, "exact_to_llama_growing": growing,
              "exact_to_llama_small": small}
    # File rule.
    f = report.get("bf16")
    if f:
        e = [f["exact"][str(l)] for l in SHARED_BF16 if str(l) in f["exact"]]
        k = [f["llama"][str(l)] for l in SHARED_BF16 if str(l) in f["llama"]]
        if e and k:
            ratio = (sum(e) / len(e)) / (sum(k) / len(k))
            detail["exact_to_bf16_over_llama_to_bf16"] = ratio
            detail["file_accounts_for_bf16_distance"] = ratio >= FILE_RATIO
    dev = report.get("device_to_exact")
    if dev is None:
        text = ("CPU half: exact-to-llama %s (x%.1f from layer 13 to layer %d)%s; "
                "the device half decides between this engine and llama.cpp's arithmetic."
                % ("grows" if growing else "does not grow", growth, n - 1,
                   ", and stays below 5e-2" if small else ""))
        detail["cpu_half"] = True
        return text, detail
    worst = [max(a, b) for a, b in zip(dev["worst_last"], dev["worst_all"])]
    good = max(worst) <= GATE_DEVICE_EXACT
    detail["device_to_exact_worst"] = max(worst)
    if not good:
        first = next(i for i, v in enumerate(worst) if v > GATE_DEVICE_EXACT)
        detail["first_layer_over_1e-3"] = first
        return ("THIS ENGINE: device-to-exact exceeds 1e-3, first at layer %d (%.2e); worst %.2e at layer %d."
                % (first, worst[first], max(worst), worst.index(max(worst)))), detail
    if growing:
        return ("LLAMA.CPP'S CPU ARITHMETIC: device-to-exact stays at most 1e-3 at every layer (worst %.1e) "
                "while exact-to-llama grows x%.1f from layer 13 to layer %d." % (max(worst), growth, n - 1)), detail
    return ("MISALIGNED EARLIER COMPARISON: device-to-exact (worst %.1e) and exact-to-llama (worst %.1e) are "
            "both small, so the earlier device-to-llama distance came from how the two were lined up."
            % (max(worst), max(report["exact_to_llama"]["worst"]))), detail


def analyse(exact, llama, device, bf16, rows, layers_n, replay=None, replay_layers=None):
    cases = sorted(exact)
    layers = list(range(layers_n))
    rep = {"layers": layers_n, "rows": rows, "cases": cases}
    e2l = curve(llama, exact, cases, layers, rows)  # llama measured from exact
    rep["exact_to_llama"] = {"mean": mean_over(e2l, layers_n), "worst": worst_over(e2l, layers_n), "per_case": e2l}
    if device:
        # device-to-exact is gated on both row sets
        d_last = curve(device, exact, cases, layers, "last")
        d_all = curve(device, exact, cases, layers, "all")
        rep["device_to_exact"] = {"mean": mean_over(d_last if rows == "last" else d_all, layers_n),
                                  "worst_last": worst_over(d_last, layers_n), "worst_all": worst_over(d_all, layers_n),
                                  "per_case": d_last if rows == "last" else d_all}
        d2l = curve(device, llama, cases, layers, rows)
        rep["device_to_llama"] = {"mean": mean_over(d2l, layers_n), "worst": worst_over(d2l, layers_n)}
    if bf16:
        out = {"exact": {}, "llama": {}, "device": {}, "cases": {}}
        for l in BF16_LAYERS:
            if l >= layers_n:
                continue
            i = BF16_LAYERS.index(l)
            per = {}
            for c in cases:
                if c not in bf16:
                    continue
                ref = bf16[c][i]
                entry = {"exact": rel(exact[c][l, -1], ref), "llama": rel(llama[c][l, -1], ref)}
                if device:
                    entry["device"] = rel(device[c][l, -1], ref)
                per[c] = entry
            if not per:
                continue
            for k in ("exact", "llama") + (("device",) if device else ()):
                out[k][str(l)] = sum(v[k] for v in per.values()) / len(per)
            out["cases"][str(l)] = per
        rep["bf16"] = out
    if replay is not None:
        r = {}
        for c in cases:
            if c not in replay:
                continue
            for j, l in enumerate(replay_layers):
                r.setdefault(str(l), {})[c] = rel(replay[c][j], exact[c][l])
        rep["replay_to_exact"] = {l: {"worst": max(v.values()), "mean": sum(v.values()) / len(v)} for l, v in r.items()}
    rep["verdict"], rep["verdict_detail"] = verdict(rep)
    return rep


def alignment(exact, llama, layer=13):
    """exact[layer] against llama[layer + shift]: the smallest distance must be at shift 0."""
    out = {}
    for shift in (-1, 0, 1):
        l2 = layer + shift
        if 0 <= l2 < next(iter(llama.values())).shape[0]:
            out[shift] = sum(rel(llama[c][l2, -1], exact[c][layer, -1]) for c in exact) / len(exact)
    return out


def print_report(rep, prior):
    n = rep["layers"]
    dev = "device_to_exact" in rep
    print("Distances to the exact run, relative L2, %s position%s, mean over %d cases (%s)"
          % (rep["rows"], "" if rep["rows"] == "last" else "s", len(rep["cases"]), ", ".join(rep["cases"])))
    head = "layer  exact->llama (worst)"
    if dev:
        head += "   device->exact (worst last/all)   device->llama"
    if "replay_to_exact" in rep:
        head += "   replay->exact"
    print(head)
    for l in range(n):
        line = "%5d  %.3e  (%.3e)" % (l, rep["exact_to_llama"]["mean"][l], rep["exact_to_llama"]["worst"][l])
        if dev:
            d = rep["device_to_exact"]
            line += "   %.3e  (%.3e / %.3e)   %.3e" % (d["mean"][l], d["worst_last"][l], d["worst_all"][l],
                                                         rep["device_to_llama"]["mean"][l])
        if "replay_to_exact" in rep:
            r = rep["replay_to_exact"].get(str(l))
            line += "   " + ("%.3e (worst %.3e)" % (r["mean"], r["worst"]) if r else "-")
        print(line)
    if "bf16" in rep:
        print("\nDistance to the BF16 transformers capture v1 (last position, mean over cases)")
        print("layer  exact        llama.cpp    %s" % ("device" if dev else ""))
        for l, v in rep["bf16"]["exact"].items():
            extra = "   %.3e" % rep["bf16"]["device"][l] if dev else ""
            print("%5s  %.3e    %.3e%s" % (l, v, rep["bf16"]["llama"][l], extra))
    if prior:
        print("\nEarlier device-to-llama (docs/artifacts/q4-taps-three-way.json, same cases, last position, "
              "denominator llama.cpp) beside the exact run's distance to llama.cpp, same denominator")
        print("layer  earlier device->llama   exact->llama   lower bound on device->exact (triangle)")
        for l, v in prior.items():
            print("%5s  %.4e             %.4e     %.1e" % (l, v["earlier_device_to_llama"], v["exact_to_llama_same_denominator"],
                                                          v["lower_bound_device_to_exact"]))
    print("\nVERDICT: " + rep["verdict"])
    for k, v in rep["verdict_detail"].items():
        print("  %s: %s" % (k, v))


def prior_device_to_llama(path, cases):
    """{layer: {case: earlier device-to-llama distance}} at the shared taps, for the given cases."""
    data = json.loads(Path(path).read_text())
    out = {}
    for layer in data["layers"]:
        vals = {name: c[str(layer)]["device_vs_llama"] for name, c in data["cases"].items() if name in cases}
        if vals:
            out[str(layer)] = vals
    return out


def prior_table(prior, exact, llama):
    """Earlier device-to-llama (denominator: llama.cpp's residual) against the exact run's distance to
    llama.cpp measured the same way. By the triangle inequality the difference is a lower bound on the
    device-to-exact distance (relative to llama.cpp's norm); a small difference proves nothing by itself."""
    out = {}
    for layer, per_case in prior.items():
        l = int(layer)
        e2l = {c: rel(exact[c][l, -1], llama[c][l, -1]) for c in per_case if c in exact}
        if not e2l:
            continue
        mean_prior = sum(per_case[c] for c in e2l) / len(e2l)
        mean_e2l = sum(e2l.values()) / len(e2l)
        bound = sum(abs(per_case[c] - e2l[c]) for c in e2l) / len(e2l)
        out[layer] = {"earlier_device_to_llama": mean_prior, "exact_to_llama_same_denominator": mean_e2l,
                      "lower_bound_device_to_exact": bound}
    return out


def selftest():
    rng = np.random.default_rng(7)
    H, T, N = 32, 5, 52
    base = np.cumsum(rng.standard_normal((N, T, H)).astype(np.float32), axis=0)
    cases = ["a", "b"]

    def noisy(rel_per_layer):
        out = {}
        for c in cases:
            b = base + 0 * (len(c))
            noise = rng.standard_normal(b.shape).astype(np.float32)
            scale = np.array(rel_per_layer, dtype=np.float32)[:, None, None] * np.linalg.norm(b, axis=2, keepdims=True) / np.sqrt(H)
            out[c] = b + noise * scale
        return out

    exact = {c: base.copy() for c in cases}
    bf = {c: np.stack([base[l, -1] * (1 + 0.02 * rng.standard_normal(H).astype(np.float32)) for l in BF16_LAYERS]) for c in cases}
    growing = [0.01 + (0.2 * max(0, l - 13) / 38) for l in range(N)]
    flat = [0.01] * N
    tiny = [1e-6] * N
    checks = []

    def run(llama_curve, dev_curve):
        llama = noisy(llama_curve)
        device = noisy(dev_curve) if dev_curve else None
        return analyse(exact, llama, device, bf, "last", N)

    r = run(growing, tiny)
    checks.append(("llama arithmetic", r["verdict"].startswith("LLAMA.CPP")))
    r = run(growing, [1e-6 if l < 20 else 0.02 for l in range(N)])
    checks.append(("engine, first layer named", r["verdict"].startswith("THIS ENGINE") and r["verdict_detail"]["first_layer_over_1e-3"] == 20))
    r = run(flat, tiny)
    checks.append(("misaligned", r["verdict"].startswith("MISALIGNED")))
    r = run(growing, None)
    checks.append(("cpu half", r["verdict"].startswith("CPU half") and r["verdict_detail"]["exact_to_llama_growing"]))
    ok = True
    for name, passed in checks:
        print("selftest %-28s %s" % (name, "ok" if passed else "FAIL"))
        ok &= passed
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exact", type=Path)
    p.add_argument("--llama", type=Path)
    p.add_argument("--device", type=Path)
    p.add_argument("--bf16", type=Path, help="v1 capture directory or capture.safetensors")
    p.add_argument("--replay", type=Path, help="device dump with replay.<case> (probe --replay-in)")
    p.add_argument("--prior-three-way", type=Path)
    p.add_argument("--rows", choices=("last", "all"), default="last")
    p.add_argument("--cases", help="comma separated; default: the cases both CPU files hold")
    p.add_argument("--report", type=Path)
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        return selftest()
    if not (a.exact and a.llama):
        p.error("--exact and --llama are required")
    ex_t = read_safetensors(a.exact)
    ll_t = read_safetensors(a.llama)
    names = sorted(k[6:] for k in ex_t if k.startswith("resid.") and f"resid.{k[6:]}" in ll_t)
    cases = a.cases.split(",") if a.cases else names
    if not cases or any(c not in names for c in cases):
        sys.exit("no common cases in %s and %s (exact has %s)" % (a.exact, a.llama, names))
    for c in cases:  # same ids, same shapes
        if f"ids.{c}" in ex_t and f"ids.{c}" in ll_t and not np.array_equal(ex_t[f"ids.{c}"], ll_t[f"ids.{c}"]):
            sys.exit(f"case {c}: the exact run and the llama.cpp capture hold different ids")
        if ex_t[f"resid.{c}"].shape != ll_t[f"resid.{c}"].shape:
            sys.exit(f"case {c}: shapes differ {ex_t[f'resid.{c}'].shape} vs {ll_t[f'resid.{c}'].shape}")
    exact = {c: ex_t[f"resid.{c}"] for c in cases}
    llama = {c: ll_t[f"resid.{c}"] for c in cases}
    n = min(v.shape[0] for v in exact.values())
    device = replay = replay_layers = None
    if a.device or a.replay:
        d_t = read_safetensors(a.device or a.replay)
        if a.device:
            miss = [c for c in cases if f"taps.{c}" not in d_t]
            if miss:
                sys.exit("device dump lacks taps for %s (run the probe with --taps all)" % miss)
            device = {c: d_t[f"taps.{c}"] for c in cases}
            for c in cases:
                if device[c].shape != exact[c].shape:
                    sys.exit(f"case {c}: device taps {device[c].shape} vs exact {exact[c].shape}; "
                             "use --taps all --tap-layers all and the q4v1 ids")
        if a.replay:
            r_t = read_safetensors(a.replay)
            replay_layers = [int(x) for x in r_t["replay_layers"]]
            replay = {c: r_t[f"replay.{c}"] for c in cases if f"replay.{c}" in r_t}
    bf16 = None
    if a.bf16:
        path = a.bf16 / "capture.safetensors" if a.bf16.is_dir() else a.bf16
        v = read_safetensors(path)
        bf16 = {c: v[f"taps.{c}"] for c in cases if f"taps.{c}" in v}
    rep = analyse(exact, llama, device, bf16, a.rows, n, replay, replay_layers)
    rep["alignment_layer13_shift_vs_mean_distance"] = {str(k): v for k, v in alignment(exact, llama).items()}
    prior = prior_table(prior_device_to_llama(a.prior_three_way, cases), exact, llama) if a.prior_three_way else None
    if prior:
        rep["prior_device_to_llama_vs_exact"] = prior
    print_report(rep, prior)
    print("alignment check, exact layer 13 against llama.cpp layer 13+shift: %s" % rep["alignment_layer13_shift_vs_mean_distance"])
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
