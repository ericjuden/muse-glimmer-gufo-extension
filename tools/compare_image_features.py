#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Three-way image feature distances for the K-quant projector (own work, MIT).

Reads safetensors files with numpy only and prints the relative L2 distances
(||a - b|| / ||b||, the second name is the reference) of the three image
feature sets of one image:

    llama   llama.cpp b11719 CPU, the projector file mmproj-kquant.gguf
            (tools/reference/llama_vision.cpp: image_features.image, pixel_values.image).
            image_features.image is mtmd's output after the parameterless RMS norm
            that llama.cpp's text graph applies to every input embedding; the
            official tower ends in the same norm. image_features_raw.image is
            the output before it (printed for information: its distance to BF16
            is about 0.31 only because the row norms differ)
    bf16    the official BF16 tower of the transformers capture v1
            (image_features.image, pixel_values.image)
    device  the device tower fed from the same GGUF, run on llama.cpp's own
            pixels (gpu.q4_vision --pixels ... --dump-features FILE:
            image_features.image); optional until the hardware round

    tools/compare_image_features.py --llama img/llama.safetensors \
        --bf16 v1/capture.safetensors [--device features.safetensors] [--json OUT]

Prints device-to-llama (the gate V-L, 5e-2), llama-to-BF16, device-to-BF16 and
the verdict of plan section 1.1: llama-to-BF16 within 0.138 +/- 0.03 and V-L
passing means the distance is the projector file's quantization. Also prints
the pixel distance llama.cpp's preprocessing against the processor's.
Exit 0 when the verdict could be reached and V-L (if present) passes, 1 on a
failed V-L, 2 on a usage or input error.
"""
import argparse
import json
import struct
import sys

import numpy as np

KEY_FEATURES = "image_features.image"
KEY_RAW = "image_features_raw.image"
KEY_PIXELS = "pixel_values.image"
V_L_GATE = 5e-2
BASELINE = 0.138
BAND = 0.03

_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}


def load(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            lo, hi = meta["data_offsets"]
            f.seek(base + lo)
            dtype = _DTYPES.get(meta["dtype"])
            if dtype is None:
                continue
            out[name] = np.frombuffer(f.read(hi - lo), dtype=dtype).reshape(meta["shape"])
    return out


def rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def verdict(llama_to_bf16, device_to_llama):
    """Plan section 1.1 rule; returns (code, text)."""
    in_band = abs(llama_to_bf16 - BASELINE) <= BAND
    if device_to_llama is None:
        if in_band:
            return "partial", (
                f"llama.cpp's features are {llama_to_bf16:.4f} from the BF16 tower, within {BASELINE} +/- {BAND}: "
                "the distance is reproduced by an independent implementation of the same projector file; "
                "V-L (device against llama.cpp) is not available yet")
        return "partial", (
            f"llama.cpp's features are {llama_to_bf16:.4f} from the BF16 tower, outside {BASELINE} +/- {BAND}; "
            "V-L not available yet")
    passes = device_to_llama <= V_L_GATE
    if in_band and passes:
        return "quantization", (
            f"llama-to-BF16 {llama_to_bf16:.4f} within {BASELINE} +/- {BAND} and V-L {device_to_llama:.4f} <= {V_L_GATE}: "
            "the distance is the projector file's quantization")
    if not passes:
        return "device", f"V-L {device_to_llama:.4f} > {V_L_GATE}: the device tower differs from llama.cpp's on the same pixels"
    return "other", (
        f"V-L passes but llama-to-BF16 {llama_to_bf16:.4f} is outside {BASELINE} +/- {BAND}: "
        "not explained by the projector file's quantization alone")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llama", required=True, help="llama.safetensors from llama_vision")
    p.add_argument("--bf16", required=True, help="capture.safetensors of the BF16 reference (v1)")
    p.add_argument("--device", help="safetensors with image_features.image from gpu.q4_vision --dump-features")
    p.add_argument("--json", help="write the numbers here")
    args = p.parse_args(argv)
    try:
        llama, bf16 = load(args.llama), load(args.bf16)
        device = load(args.device) if args.device else None
        result = {"gate_V_L": V_L_GATE, "baseline": BASELINE, "band": BAND}
        if KEY_PIXELS in llama and KEY_PIXELS in bf16:
            result["pixels_llama_to_processor"] = rel_l2(llama[KEY_PIXELS], bf16[KEY_PIXELS])
            result["pixels_max_abs"] = float(np.abs(llama[KEY_PIXELS].astype(np.float64) - bf16[KEY_PIXELS]).max())
        result["llama_to_bf16"] = rel_l2(llama[KEY_FEATURES], bf16[KEY_FEATURES])
        if KEY_RAW in llama:
            result["llama_raw_to_bf16"] = rel_l2(llama[KEY_RAW], bf16[KEY_FEATURES])
        result["llama_to_bf16_cosine"] = cosine(llama[KEY_FEATURES], bf16[KEY_FEATURES])
        result["device_to_llama"] = result["device_to_bf16"] = None
        if device is not None:
            result["device_to_llama"] = rel_l2(device[KEY_FEATURES], llama[KEY_FEATURES])
            result["device_to_bf16"] = rel_l2(device[KEY_FEATURES], bf16[KEY_FEATURES])
    except (OSError, KeyError, ValueError) as failure:
        print(f"compare_image_features: {failure}", file=sys.stderr)
        return 2
    code, text = verdict(result["llama_to_bf16"], result["device_to_llama"])
    result["verdict"], result["verdict_text"] = code, text
    if "pixels_llama_to_processor" in result:
        print(f"pixels, llama.cpp against the processor: rel L2 {result['pixels_llama_to_processor']:.3e}, "
              f"max abs {result['pixels_max_abs']:.3e}")
    print(f"llama-to-BF16   : rel L2 {result['llama_to_bf16']:.4f} (cosine {result['llama_to_bf16_cosine']:.5f})")
    if "llama_raw_to_bf16" in result:
        print(f"llama-raw-to-BF16: rel L2 {result['llama_raw_to_bf16']:.4f} (mtmd output before the text graph's RMS norm; information)")
    if device is not None:
        print(f"device-to-llama : rel L2 {result['device_to_llama']:.4f} (gate V-L {V_L_GATE})")
        print(f"device-to-BF16  : rel L2 {result['device_to_bf16']:.4f} (reported, not gated)")
    else:
        print("device-to-llama : not available (no --device)")
        print("device-to-BF16  : not available (no --device)")
    print(f"verdict: {code}: {text}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
    return 1 if code == "device" else 0


if __name__ == "__main__":
    sys.exit(main())
