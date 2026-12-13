#!/usr/bin/env python3
# Goldens for muse_glimmer.image: the Muse-Glimmer image processor of
# transformers 5.17.0 (a torchvision backend) run on deterministic images.
# Own work (MIT). Needs torch, torchvision >= 0.27, Pillow and transformers;
# see tools/reference/env-vision.nix. CPU only, offline, no model weights.
#
#   python3 -I tools/reference/make_image_goldens.py \
#     --processor-config tests/fixtures/processor_config.json \
#     --out tests/fixtures/vision
#
# Writes into --out:
#   *.png                  the PNG inputs of the "png" cases
#   resized_<case>.png     the processor's resized RGB image (when small)
#   image_goldens.json     per case: target size, grid, token count, SHA-256 of
#                          the resized RGB bytes (HWC) and of pixel_values
#                          (float32, little endian, [patches][1176])
#   pixel_values_<case>.safetensors  full pixel_values of the smallest case
#   smart_resize.txt       "h w target_h target_w" for 6,000+ sizes
#   resize_sweep.txt       "in_h in_w out_h out_w seed sha256" for the uint8
#                          Lanczos resize alone, on LCG noise images
import argparse
import hashlib
import io
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import PIL  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
import transformers  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers.image_processing_backends import TorchvisionBackend  # noqa: E402
from transformers.image_utils import PILImageResampling, SizeDict  # noqa: E402
from transformers.models.muse_glimmer import image_processing_muse_glimmer as ipm  # noqa: E402

from vision_patterns import noise, pattern  # noqa: E402


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    # No ancillary chunks: no gamma, no sRGB, no EXIF, no text.
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def torch_resize(chw_uint8: torch.Tensor, height: int, width: int) -> torch.Tensor:
    # The exact call MuseGlimmerImageProcessor.resize makes after smart_resize.
    backend = TorchvisionBackend.resize
    processor = PROCESSOR
    return backend(processor, chw_uint8, SizeDict(height=height, width=width),
                   resample=PILImageResampling(RESAMPLE), antialias=True)


def pixel_values_from_resized(resized_chw: torch.Tensor) -> torch.Tensor:
    # Rescale and normalize as the processor fuses them, then patchify.
    stacked = resized_chw[None]
    normalized = PROCESSOR.rescale_and_normalize(
        stacked, True, PROCESSOR.rescale_factor, True, tuple(PROCESSOR.image_mean),
        tuple(PROCESSOR.image_std))
    patches, _, _ = PROCESSOR.patchify(normalized, PROCESSOR.patch_size,
                                       PROCESSOR.temporal_patch_size)
    return patches[0]


def run_case(name, image: Image.Image, out_dir, cases, keep_png_limit):
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    result = PROCESSOR(images=image, return_tensors="pt")
    pixel_values = result["pixel_values"].contiguous()
    grid = result["image_grid_thw"][0].tolist()
    height, width = rgb.height, rgb.width
    target_h, target_w = ipm.smart_resize(height, width, PROCESSOR.patch_size * PROCESSOR.merge_size,
                                          PROCESSOR.max_image_tokens)
    chw = torch.as_tensor(np.array(rgb, copy=True)).permute(2, 0, 1)
    resized = torch_resize(chw, target_h, target_w)
    again = pixel_values_from_resized(resized)
    if not torch.equal(again, pixel_values):
        raise SystemExit(f"{name}: decomposition does not reproduce the processor")
    assert grid == [1, target_h // 14, target_w // 14], (grid, target_h, target_w)
    resized_hwc = resized.permute(1, 2, 0).contiguous().numpy()
    entry = {
        "name": name,
        "input_height": height,
        "input_width": width,
        "target_height": target_h,
        "target_width": target_w,
        "grid_h": grid[1],
        "grid_w": grid[2],
        "patches": int(pixel_values.shape[0]),
        "image_tokens": int(pixel_values.shape[0] // 4),
        "resized_sha256": sha(resized_hwc.tobytes()),
        "pixel_values_sha256": sha(pixel_values.numpy().astype("<f4").tobytes()),
    }
    # Pillow's own LANCZOS for comparison (documentation only: not the reference).
    pil = np.array(rgb.resize((target_w, target_h), Image.LANCZOS))
    entry["pillow_lanczos_mismatch"] = int((pil != resized_hwc).sum())
    entry["pillow_lanczos_max_abs"] = int(np.abs(pil.astype(int) - resized_hwc.astype(int)).max())
    data = png_bytes(Image.fromarray(resized_hwc))
    if len(data) <= keep_png_limit:
        file = f"resized_{name}.png"
        with open(os.path.join(out_dir, file), "wb") as f:
            f.write(data)
        entry["resized_png"] = file
    cases.append(entry)
    return pixel_values


def main():
    global PROCESSOR, RESAMPLE
    parser = argparse.ArgumentParser()
    parser.add_argument("--processor-config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep-png-limit", type=int, default=400_000)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    config = json.load(open(args.processor_config))["image_processor"]
    assert config.pop("image_processor_type") == "MuseGlimmerImageProcessor"
    RESAMPLE = config["resample"]
    PROCESSOR = ipm.MuseGlimmerImageProcessor(**config)

    torch.set_num_threads(4)
    env = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "pillow": PIL.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "resample": RESAMPLE,
        "resample_name": PILImageResampling(RESAMPLE).name,
    }

    cases = []
    # PNG inputs, committed beside the goldens and decoded by Gufo in the test.
    png_cases = [
        ("odd_211x333", Image.fromarray(pattern(211, 333, 1))),
        ("noise_37x50", Image.fromarray(noise(37, 50, 7))),
        ("gray_45x45", Image.fromarray(np.ascontiguousarray(pattern(45, 45, 6)[:, :, 1]))),
    ]
    rgba = np.concatenate([pattern(64, 96, 8),
                           (np.arange(64 * 96, dtype=np.int64).reshape(64, 96, 1) * 7 % 256).astype(np.uint8)],
                          axis=2)
    png_cases.append(("rgba_64x96", Image.fromarray(rgba)))
    smallest = None
    for name, image in png_cases:
        data = png_bytes(image)
        file = f"{name}.png"
        with open(os.path.join(args.out, file), "wb") as f:
            f.write(data)
        decoded = Image.open(io.BytesIO(data))
        decoded.load()
        values = run_case(name, decoded, args.out, cases, args.keep_png_limit)
        cases[-1]["source"] = "png:" + file
        cases[-1]["input_mode"] = decoded.mode
        if smallest is None or values.shape[0] < smallest[1].shape[0]:
            smallest = (name, values)

    # Procedural inputs (tests/vision/image_support.hpp Pattern rebuilds them).
    for name, (h, w, salt) in {
        "square_448": (448, 448, 2),
        "tall_1000x300": (1000, 300, 3),
        "wide_90x700": (90, 700, 4),
        "cap_2048x2304": (2048, 2304, 5),
    }.items():
        run_case(name, Image.fromarray(pattern(h, w, salt)), args.out, cases, args.keep_png_limit)
        cases[-1]["source"] = f"pattern:{h},{w},{salt}"

    name, values = smallest
    save_file({"pixel_values": values}, os.path.join(args.out, f"pixel_values_{name}.safetensors"))

    with open(os.path.join(args.out, "image_goldens.json"), "w") as f:
        json.dump({"env": env, "full_pixel_values_case": name, "cases": cases}, f, indent=1)
        f.write("\n")

    # smart_resize: every size up to 64 x 64 (ties included), then random sizes.
    rng = random.Random(1297)
    sizes = [(h, w) for h in range(1, 65) for w in range(1, 65)]
    for _ in range(2500):
        sizes.append((int(math.exp(rng.uniform(0, math.log(9000)))),
                      int(math.exp(rng.uniform(0, math.log(9000))))))
    sizes += [(1, 9000), (9000, 1), (28, 28), (56, 56), (1792, 1792), (1793, 1792), (2048, 2304)]
    with open(os.path.join(args.out, "smart_resize.txt"), "w") as f:
        f.write("# h w target_h target_w (transformers %s smart_resize, patch 28, 4096 tokens)\n"
                % transformers.__version__)
        for h, w in sizes:
            th, tw = ipm.smart_resize(h, w, 28, 4096)
            f.write(f"{h} {w} {th} {tw}\n")

    # The uint8 Lanczos resize alone, on noise, over random sizes.
    with open(os.path.join(args.out, "resize_sweep.txt"), "w") as f:
        f.write("# in_h in_w out_h out_w seed sha256(resized HWC uint8)\n")
        rng = random.Random(8770)
        shapes = [(1, 1, 3, 5), (5, 3, 1, 1), (2, 300, 2, 7), (300, 2, 9, 2), (17, 17, 17, 40),
                  (40, 17, 40, 17)]
        while len(shapes) < 60:
            shapes.append(tuple(rng.randint(1, 160) for _ in range(4)))
        for i, (ih, iw, oh, ow) in enumerate(shapes):
            seed = 1000 + i
            image = noise(ih, iw, seed)
            chw = torch.as_tensor(image).permute(2, 0, 1)
            resized = torch_resize(chw, oh, ow).permute(1, 2, 0).contiguous().numpy()
            f.write(f"{ih} {iw} {oh} {ow} {seed} {sha(resized.tobytes())}\n")
    print(json.dumps(env))
    for case in cases:
        print(case["name"], case["target_height"], case["target_width"], case["image_tokens"],
              "pillow mismatches", case["pillow_lanczos_mismatch"], "max", case["pillow_lanczos_max_abs"])


PROCESSOR = None
RESAMPLE = None

if __name__ == "__main__":
    main()
