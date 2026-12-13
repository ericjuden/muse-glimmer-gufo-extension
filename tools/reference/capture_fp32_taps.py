#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""FP32 reference taps for calibrating T5 (docs/QUALITY.md).

The v1 capture is transformers in BF16, the same precision as the device, so the
two differ by rounding-order drift that grows with depth. To tell drift from a
bug, this script runs the same model in FP32 on the CPU, one decoder layer at a
time (each layer's and the head's BF16 weights are widened to FP32 just before
they run and the mapped BF16 tensors are put back after, so the process holds
about 8 GB besides the mapped weights), and
records for the same inputs as the v1 capture:

  taps_fp32.<case>        [6, H]   residual after layers 0, 13, 25, 37, 50, 51,
                                    last position (the 8 chat cases)
  logits_last_fp32.<case> [V]      last-position logits (chat cases)
  resid_fp32.<case>       [51, T, H] residual after layers 0..50, every position
                                    (the 2 lens cases)

With --image only: image_features_fp32.image [tokens, H], the projected image
features (tower, adapter, projection, feature norm in FP32, about 8 GB) for
the capture's pixel_values.image and grid.image, to calibrate V2.

The token ids are read from the v1 capture (`ids.<case>`), so nothing is
re-tokenized. CPU only, offline, no GPU visible.

    python3 -I capture_fp32_taps.py --model-dir DIR --reference V1_DIR --out OUT.safetensors
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

CHAT_TAPS = (0, 13, 25, 37, 50, 51)


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="the v1 capture directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "24")))
    parser.add_argument("--image", action="store_true", help="only the image features (V2 calibration)")
    args = parser.parse_args()
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if os.environ.get(var, None) != "":
            sys.exit("run with %s set to the empty string (CPU only)" % var)
    import safetensors.torch
    import torch
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

    torch.set_num_threads(args.threads)
    started = time.monotonic()
    ref = safetensors.torch.load_file(str(args.reference / "capture.safetensors"))
    chat = sorted(k.split(".", 1)[1] for k in ref if k.startswith("taps."))
    lens = sorted(k.split(".", 1)[1] for k in ref if k.startswith("resid."))
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
        trust_remote_code=False, low_cpu_mem_usage=True)
    model.eval()
    if args.image:
        inner = model.model
        for module in (inner.vision_tower, inner.vision_adapter, inner.vision_projection, inner.perception_emb_norm):
            module.float()
        t0 = time.monotonic()
        with torch.inference_mode():
            features = inner.get_image_features(ref["pixel_values.image"].float(), ref["grid.image"]).pooler_output
        features = torch.cat(list(features), dim=0)
        if features.dtype != torch.float32:
            raise SystemExit("image features came out as %s, not float32" % features.dtype)
        safetensors.torch.save_file({"image_features_fp32.image": features.float().contiguous()}, str(args.out))
        meta = {"schema": "muse-glimmer-fp32-image-v1", "shape": list(features.shape),
                "seconds": round(time.monotonic() - t0, 1), "torch": torch.__version__,
                "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
        args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
        log("image features %s in %.0f s written to %s" % (list(features.shape), meta["seconds"], args.out))
        return 0
    lm = model.model.language_model
    n_layers = lm.config.num_hidden_layers
    # Small modules outside the decoder layers are widened once (norms, rotary tables). The
    # embedding stays BF16 and its rows are widened after the lookup (exact: a lookup does no
    # arithmetic). The decoder layers and the head are widened one at a time, just before they
    # run, and their mapped BF16 tensors are put back afterwards.
    for name, child in lm.named_children():
        if name not in ("layers", "embed_tokens"):
            child.float()
    lm.embed_tokens.register_forward_hook(lambda _m, _i, output: output.float())

    def widen(module, _args, _kwargs):
        module._muse_bf16 = {n: p.data for n, p in module.named_parameters(recurse=True)}
        for p in module.parameters(recurse=True):
            p.data = p.data.float()

    def restore(module, _args, _kwargs, _output):
        for n, p in module.named_parameters(recurse=True):
            p.data = module._muse_bf16[n]
        del module._muse_bf16

    model.lm_head.register_forward_pre_hook(widen, with_kwargs=True)
    model.lm_head.register_forward_hook(restore, with_kwargs=True)

    captured: dict[int, torch.Tensor] = {}

    def restore_and_tap(index):
        def hook(module, _args, _kwargs, output):
            for n, p in module.named_parameters(recurse=True):
                p.data = module._muse_bf16[n]
            del module._muse_bf16
            tensor = output[0] if isinstance(output, tuple) else output
            if tensor.dtype != torch.float32:
                raise SystemExit("layer %d ran in %s, not float32" % (index, tensor.dtype))
            captured[index] = tensor.detach()[0].clone()
        return hook

    for index, layer in enumerate(lm.layers):
        layer.register_forward_pre_hook(widen, with_kwargs=True)
        layer.register_forward_hook(restore_and_tap(index), with_kwargs=True)

    out: dict[str, torch.Tensor] = {}
    meta = {"schema": "muse-glimmer-fp32-taps-v1", "cases": {}, "taps": list(CHAT_TAPS)}
    for case in chat + lens:
        t0 = time.monotonic()
        ids = ref["ids." + case].to(torch.int64).unsqueeze(0)
        captured.clear()
        with torch.inference_mode():
            result = model(input_ids=ids, use_cache=False)
        logits = result.logits[0].float()
        if case in chat:
            out["taps_fp32." + case] = torch.stack([captured[l][-1] for l in CHAT_TAPS]).float().contiguous()
            out["logits_last_fp32." + case] = logits[-1].contiguous()
        else:
            out["resid_fp32." + case] = torch.stack([captured[l] for l in range(n_layers - 1)]).float().contiguous()
        meta["cases"][case] = {"tokens": int(ids.shape[1]), "seconds": round(time.monotonic() - t0, 1),
                               "top1_last": int(logits[-1].argmax())}
        log("%s: %d tokens in %.0f s" % (case, ids.shape[1], time.monotonic() - t0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(out, str(args.out))
    meta["total_s"] = round(time.monotonic() - started, 1)
    meta["max_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    meta["torch"] = torch.__version__
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    log("written %s (%.0f s)" % (args.out, meta["total_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
