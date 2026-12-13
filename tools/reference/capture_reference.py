#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Structure follows mecattaf/hy-memory-gufo-extension @ 8f420cae
# tools/capture_reference.py (Apache-2.0): offline eager transformers capture,
# provenance record, per-case outputs. Everything here is rewritten for
# Muse-Glimmer.
"""Capture the transformers reference of Muse-Glimmer-30B on the CPU (v1).

Loads MuseGlimmerForConditionalGeneration from a local directory with
dtype=torch.bfloat16, eager attention, local files only and no remote code,
checks the file sizes against models.lock.json, and writes
  <out>/capture.safetensors   tensors, named <kind>.<case>
  <out>/capture.json          prompts, margins, env, versions, hashes, timings
  <out>/DONE                  written last
Needs about 64 GB of RAM for the real model: run it as a kit job, CPU only.

Tensors (all float32 unless noted; T = prompt tokens):
  chat cases    ids.<c> int64[T], top1.<c> int64[T], margin.<c> [T] (reference
                top-1 minus top-2 logit at each position, teacher forced),
                logits_last.<c> [V], taps.<c> [6, H] (residual after layers
                0,13,25,37,50,51 at the last position), greedy.<c> int64[32],
                greedy_margin.<c> [32]
  image case    ids.image, top1.image, margin.image, logits_last.image,
                pixel_values.image [N, 1176], grid.image int64[1, 3],
                image_features.image [tokens, H], greedy.image int64[16],
                greedy_margin.image
  lens cases    ids.<c>, resid.<c> [51, T, H] (layer l output, source layers
                0..50), lens_top10_ids.<c> int64[51, T, 10], lens_top10_probs.<c>,
                anchor_top10_ids.<c> int64[T, 10], anchor_top10_probs.<c>
The residual after layer l is hidden_states[l + 1] for l < 51. transformers
ties hidden_states[52] to the final norm output, so layer 51's residual is taken
with a forward hook on the layer itself, and the tie is checked and recorded.

Run (kit job, CPU only):
  python3 -I capture_reference.py --model-dir DIR --out-dir OUT --lens-dir LENSDIR
Dry run on a small random model that the script builds itself (under 16 GiB):
  python3 -I capture_reference.py --tiny --model-dir TOKENIZER_DIR --out-dir OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CHAT_TAPS = (0, 13, 25, 37, 50, 51)
LENS_FILE = "Muse-Glimmer-30B_jacobian_lens.pt"
LENS_FILE_BYTES = 4518854369
LENS_CONSTANT = 0.19611613513818404
LENS_SOFTCAP = 20.0
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json",
                   "generation_config.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def require_cpu_only() -> None:
    hidden = {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
    if any(v != "" for v in hidden.values()):
        sys.exit("refusing to run: GPU visibility variables must be set and empty: %r" % hidden)


def verify_sizes(model_dir: Path, lock_path: Path) -> dict:
    lock = json.loads(lock_path.read_text())
    files = lock["models"]["muse-glimmer-30b"]["weights"]["files"]
    checked = {}
    for item in files:
        path = model_dir / item["path"]
        size = path.stat().st_size
        if size != item["size"]:
            sys.exit("size mismatch for %s: %d on disk, %d in models.lock.json" % (item["path"], size, item["size"]))
        checked[item["path"]] = {"bytes": size, "sha256_lock": item["sha256"]}
    return checked


def rel_l2(a, b) -> float:
    import torch
    a = a.double()
    b = b.double()
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-30))


def build_tiny(tokenizer_dir: Path, out: Path) -> Path:
    """Write a small random Muse model next to the real tokenizer files."""
    import torch
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

    config = json.loads((tokenizer_dir / "config.json").read_text())
    text = config["text_config"]
    layers = 8
    text.update(hidden_size=48, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=96,
                num_hidden_layers=layers, sliding_window=8,
                layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * (layers // 4),
                layer_rope_theta=([500000.0] * 3 + [0]) * (layers // 4))
    vision = config["vision_config"]
    vision.update(hidden_size=64, num_attention_heads=4, intermediate_size=128, num_hidden_layers=4,
                  layer_types=["window_attention"] * 3 + ["full_attention"])
    config.update(out_hidden_size=64 * vision["merge_size"] ** 2, projector_hidden_size=64)
    cfg = MuseGlimmerConfig.from_dict(config)
    torch.manual_seed(1234)
    model = MuseGlimmerForConditionalGeneration(cfg)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 1:  # norm weights and biases: random, so that no term is a no-op
                param.copy_(torch.randn_like(param) * 0.1)
    model = model.to(torch.bfloat16).eval()
    target = out / "tiny-model"
    model.save_pretrained(target, safe_serialization=True)
    for name in TOKENIZER_FILES:
        (target / name).write_bytes((tokenizer_dir / name).read_bytes())
    # a random lens in the card's layout: J[l] float16 [H, H] for source layers 0..layers-2
    g = torch.Generator().manual_seed(99)
    hidden = 48
    jac = [(torch.eye(hidden) + 0.05 * torch.randn(hidden, hidden, generator=g)).half() for _ in range(layers - 1)]
    lens_dir = out / "tiny-lens"
    lens_dir.mkdir(exist_ok=True)
    torch.save({"J": jac, "n_prompts": 3, "source_layers": list(range(layers - 1)), "d_model": hidden},
               lens_dir / LENS_FILE)
    return target


class Tap:
    """Forward hooks on decoder layers: layer outputs, pre final norm."""

    def __init__(self, layers, wanted):
        self.out = {}
        self.handles = []
        self.active = False
        for index in wanted:
            self.handles.append(layers[index].register_forward_hook(self._make(index)))

    def _make(self, index):
        def hook(_module, _inputs, output):
            if self.active:
                tensor = output[0] if isinstance(output, tuple) else output
                self.out[index] = tensor.detach().float().clone()
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()


def top2(logits):
    """logits [T, V] float -> top-1 ids [T], margin [T]."""
    import torch
    values, ids = torch.topk(logits, 2, dim=-1)
    return ids[:, 0], values[:, 0] - values[:, 1]


def run_case(model, tap, input_ids, n_greedy, extra=None, want_all_taps=False):
    """Teacher-forced prefill with cache, then n_greedy greedy steps."""
    import torch
    extra = extra or {}
    tap.out.clear()
    tap.active = True
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True, **extra)
    tap.active = False
    logits = out.logits[0].float()
    top1, margin = top2(logits)
    hidden = [h[0].float() for h in out.hidden_states]
    result = {"logits": logits, "top1": top1, "margin": margin, "hooks": dict(tap.out), "hidden_states": hidden}
    cache = out.past_key_values
    greedy, greedy_margin = [], []
    last = logits[-1]
    with torch.inference_mode():
        for _ in range(n_greedy):
            values, ids = torch.topk(last, 2)
            greedy.append(int(ids[0]))
            greedy_margin.append(float(values[0] - values[1]))
            step = model(input_ids=torch.tensor([[greedy[-1]]]), past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            last = step.logits[0, -1].float()
    result["greedy"] = greedy
    result["greedy_margin"] = greedy_margin
    return result


def lens_readout(model, residuals, jac, source_layers, hidden_size):
    """residuals [L, T, H] fp32; returns top-10 ids/probs [L, T, 10] by the card's formula."""
    import torch
    norm = model.model.language_model.norm
    head = model.lm_head
    ids_all, probs_all = [], []
    with torch.inference_mode():
        for row, layer in enumerate(source_layers):
            matrix = jac[layer].float()
            moved = residuals[row] @ matrix.T            # J_l h_l, fp32
            normed = norm(moved.to(head.weight.dtype))    # final norm, bf16 in and out
            logits = head(normed).float()
            z = LENS_SOFTCAP * torch.tanh(LENS_CONSTANT * logits / LENS_SOFTCAP)
            probs = torch.softmax(z, dim=-1)
            values, ids = torch.topk(probs, 10, dim=-1)
            ids_all.append(ids)
            probs_all.append(values)
    return torch.stack(ids_all), torch.stack(probs_all)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="the Library copy of the model (with --tiny: a directory with the small files only)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=HERE / "prompts.json")
    parser.add_argument("--lock", type=Path, default=HERE.parent.parent / "models.lock.json")
    parser.add_argument("--lens-dir", type=Path, help="directory with the Jacobian lens .pt file")
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument("--skip-lens", action="store_true")
    parser.add_argument("--tiny", action="store_true", help="dry run on a small random model built here")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "24")))
    parser.add_argument("--expected-transformers", default="5.17.0")
    args = parser.parse_args()

    require_cpu_only()
    import numpy as np
    import safetensors
    import safetensors.torch
    import torch
    import transformers
    import transformers.models.muse_glimmer.modeling_muse_glimmer as modeling
    from transformers import AutoProcessor, AutoTokenizer
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

    if transformers.__version__ != args.expected_transformers:
        sys.exit("expected transformers %s, got %s" % (args.expected_transformers, transformers.__version__))
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    timings = {}
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "DONE").unlink(missing_ok=True)
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    date = prompts["current_date"]

    if args.tiny:
        model_dir = build_tiny(args.model_dir, out)
        lens_dir = out / "tiny-lens"
        sizes = {}
        log("tiny random model built")
    else:
        model_dir = args.model_dir
        lens_dir = args.lens_dir
        sizes = verify_sizes(model_dir, args.lock)
        log("file sizes match models.lock.json (%d files)" % len(sizes))
    timings["verify_s"] = time.monotonic() - started

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    t0 = time.monotonic()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
        trust_remote_code=False, low_cpu_mem_usage=True)
    model.eval()
    timings["load_s"] = time.monotonic() - t0
    log("model loaded in %.0f s" % timings["load_s"])
    text_cfg = model.config.text_config
    n_layers = text_cfg.num_hidden_layers
    hidden_size = text_cfg.hidden_size
    taps = CHAT_TAPS if n_layers == 52 else (0, n_layers // 4, n_layers // 2 - 1, 3 * n_layers // 4 - 2, n_layers - 2, n_layers - 1)
    layers = model.model.language_model.layers
    tap = Tap(layers, sorted(set(range(n_layers - 1)) | set(taps)))
    tensors: dict = {}
    record: dict = {"chat": {}, "image": None, "lens": None}

    def tie_check(result):
        """hooks[l] equals hidden_states[l+1] for l < last; the last is tied to the final norm."""
        worst = max(float((result["hooks"][l] - result["hidden_states"][l + 1]).abs().max()) for l in range(n_layers - 1))
        norm = model.model.language_model.norm
        with torch.inference_mode():
            renorm = norm(result["hooks"][n_layers - 1].to(torch.bfloat16)).float()
        last_gap = float((renorm - result["hidden_states"][n_layers]).abs().max())
        raw_gap = float((result["hooks"][n_layers - 1] - result["hidden_states"][n_layers]).abs().max())
        return {"max_abs_hooks_vs_hidden_states_below_last": worst,
                "last_hidden_state_is_final_norm_output": last_gap == 0.0 or last_gap < 1e-6,
                "max_abs_last_hook_vs_hidden_states_last": raw_gap}

    # ---- chat prompts ----
    n_greedy = prompts["greedy_chat_tokens"]
    for case in prompts["chat_prompts"]:
        name = case["name"]
        t0 = time.monotonic()
        rendered = tokenizer.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True,
                                                 current_date=date)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        input_ids = torch.tensor([ids])
        result = run_case(model, tap, input_ids, n_greedy)
        tensors["ids." + name] = torch.tensor(ids, dtype=torch.int64)
        tensors["top1." + name] = result["top1"].to(torch.int64)
        tensors["margin." + name] = result["margin"].float()
        tensors["logits_last." + name] = result["logits"][-1].float().contiguous()
        tensors["taps." + name] = torch.stack([result["hooks"][l][0, -1] for l in taps]).float().contiguous()
        tensors["greedy." + name] = torch.tensor(result["greedy"], dtype=torch.int64)
        tensors["greedy_margin." + name] = torch.tensor(result["greedy_margin"], dtype=torch.float32)
        entry = {"messages": case["messages"], "rendered": rendered, "n_tokens": len(ids),
                 "greedy_text": tokenizer.decode(result["greedy"], skip_special_tokens=False),
                 "greedy_hits_eos": any(t in (200001, 200008) for t in result["greedy"]),
                 "min_margin_prompt": float(result["margin"].min()),
                 "positions_margin_ge_1": int((result["margin"] >= 1.0).sum()),
                 "seconds": round(time.monotonic() - t0, 1)}
        if name == prompts["chat_prompts"][0]["name"]:
            entry["tap_check"] = tie_check(result)
        record["chat"][name] = entry
        log("chat %s: %d tokens, %s" % (name, len(ids), repr(entry["greedy_text"][:60])))
    timings["chat_s"] = time.monotonic() - started - timings["verify_s"] - timings["load_s"]

    # ---- image prompt ----
    if args.skip_vision:
        record["image"] = {"skipped": "--skip-vision"}
    else:
        try:
            from synthetic_image import pattern_v1, rgb_sha256
            from PIL import Image
            image = pattern_v1(prompts["image_prompt"]["image"]["size"])
            pil = Image.fromarray(image, "RGB")
            processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
            messages = [{"role": "user", "content": [{"type": "image"},
                                                       {"type": "text", "text": prompts["image_prompt"]["text"]}]}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                     current_date=date)
            inputs = processor(text=[rendered], images=[pil], return_tensors="pt")
            ids = inputs["input_ids"][0].tolist()
            n_patch = ids.count(model.config.image_token_id)
            t0 = time.monotonic()
            with torch.inference_mode():
                features = model.get_image_features(inputs["pixel_values"].to(torch.bfloat16),
                                                    inputs["image_grid_thw"]).pooler_output
                features = torch.cat(list(features), dim=0).float()
            result = run_case(model, tap, inputs["input_ids"], prompts["greedy_image_tokens"],
                              extra={"pixel_values": inputs["pixel_values"].to(torch.bfloat16),
                                     "image_grid_thw": inputs["image_grid_thw"]})
            tensors["ids.image"] = torch.tensor(ids, dtype=torch.int64)
            tensors["top1.image"] = result["top1"].to(torch.int64)
            tensors["margin.image"] = result["margin"].float()
            tensors["logits_last.image"] = result["logits"][-1].float().contiguous()
            tensors["pixel_values.image"] = inputs["pixel_values"].float().contiguous()
            tensors["grid.image"] = inputs["image_grid_thw"].to(torch.int64)
            tensors["image_features.image"] = features.contiguous()
            tensors["greedy.image"] = torch.tensor(result["greedy"], dtype=torch.int64)
            tensors["greedy_margin.image"] = torch.tensor(result["greedy_margin"], dtype=torch.float32)
            record["image"] = {"rendered_before_processor": rendered, "n_tokens": len(ids), "n_patch_tokens": n_patch,
                               "grid_thw": inputs["image_grid_thw"].tolist(),
                               "image_rgb_sha256": rgb_sha256(image),
                               "pixel_values_dtype_fed": "bfloat16", "pixel_values_shape": list(inputs["pixel_values"].shape),
                               "pixel_values_sha256": hashlib.sha256(inputs["pixel_values"].float().numpy().tobytes()).hexdigest(),
                               "greedy_text": tokenizer.decode(result["greedy"], skip_special_tokens=False),
                               "seconds": round(time.monotonic() - t0, 1)}
            log("image: %d tokens (%d patches), %s" % (len(ids), n_patch, repr(record["image"]["greedy_text"][:60])))
        except Exception as error:  # recorded, not hidden: the chat part stays valid
            record["image"] = {"failed": "%s: %s" % (type(error).__name__, error)}
            log("image part failed: %s" % record["image"]["failed"])
            if os.environ.get("MUSE_REF_STRICT"):
                raise

    # ---- lens prompts ----
    lens_file = (lens_dir / LENS_FILE) if lens_dir else None
    if args.skip_lens:
        record["lens"] = {"skipped": "--skip-lens"}
    elif lens_file is None or not lens_file.is_file():
        record["lens"] = {"skipped": "lens artifact absent (%s)" % (lens_file.name if lens_file else "no --lens-dir")}
        log("lens skipped: " + record["lens"]["skipped"])
    else:
        t0 = time.monotonic()
        size = lens_file.stat().st_size
        if not args.tiny and size != LENS_FILE_BYTES:
            sys.exit("lens file size %d differs from the pinned %d" % (size, LENS_FILE_BYTES))
        lens = torch.load(lens_file, map_location="cpu", weights_only=True, mmap=True)
        source_layers = sorted(lens["source_layers"])
        if source_layers != list(range(n_layers - 1)) or lens["d_model"] != hidden_size:
            sys.exit("lens layout differs from the model: %s layers, d_model %s" % (len(source_layers), lens["d_model"]))
        jac = lens["J"]
        record["lens"] = {"file": lens_file.name, "bytes": size, "n_prompts_fitted": lens["n_prompts"],
                          "source_layers": [source_layers[0], source_layers[-1]], "constant": LENS_CONSTANT,
                          "softcap": LENS_SOFTCAP, "cases": {},
                          "readout": "z = 20*tanh(c * lm_head(final_norm(bf16(J_l h_l))) / 20), softmax fp32, h_l = layer l output (hook), "
                                     "J_l fp16 -> fp32, anchor = the model's own last-layer logits"}
        for case in prompts["lens_prompts"]:
            name = case["name"]
            ids = tokenizer.encode(case["text"], add_special_tokens=True)
            result = run_case(model, tap, torch.tensor([ids]), 0)
            resid = torch.stack([result["hooks"][l][0] for l in source_layers])  # [L, T, H]
            lens_ids, lens_probs = lens_readout(model, resid, jac, source_layers, hidden_size)
            anchor = torch.softmax(result["logits"], dim=-1)
            a_probs, a_ids = torch.topk(anchor, 10, dim=-1)
            tensors["ids." + name] = torch.tensor(ids, dtype=torch.int64)
            tensors["resid." + name] = resid.contiguous()
            tensors["lens_top10_ids." + name] = lens_ids.to(torch.int64).contiguous()
            tensors["lens_top10_probs." + name] = lens_probs.float().contiguous()
            tensors["anchor_top10_ids." + name] = a_ids.to(torch.int64).contiguous()
            tensors["anchor_top10_probs." + name] = a_probs.float().contiguous()
            record["lens"]["cases"][name] = {"text": case["text"], "n_tokens": len(ids),
                                             "lens_top1_last_position_by_layer": [tokenizer.decode([int(i)]) for i in lens_ids[:, -1, 0]]}
            log("lens %s: %d tokens, last-layer lens top1 %r" % (name, len(ids), record["lens"]["cases"][name]["lens_top1_last_position_by_layer"][-1]))
        timings["lens_s"] = time.monotonic() - t0

    tap.close()
    # ---- write ----
    capture = out / "capture.safetensors"
    safetensors.torch.save_file({k: v.contiguous().clone() for k, v in tensors.items()}, str(capture))
    timings["total_s"] = time.monotonic() - started
    source = Path(modeling.__file__)
    meta = {
        "schema": "muse-glimmer-reference-capture-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tiny_dry_run": args.tiny,
        "model": {"repo": "meta-models/Muse-Glimmer-30B", "revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
                  "n_layers": n_layers, "hidden_size": hidden_size, "taps": list(taps),
                  "files": sizes, "config_sha256": sha256(model_dir / "config.json")},
        "reference": {"dtype": "bfloat16", "attn_implementation": "eager", "device": "cpu", "local_files_only": True,
                      "trust_remote_code": False, "greedy": "own loop with cache, no EOS stop, argmax lowest index"},
        "env": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
                "safetensors": safetensors.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
                "platform": platform.platform(), "cpu_only": True,
                "gpu_visibility": {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}},
        "hashes": {"capture.safetensors": sha256(capture), "prompts.json": sha256(args.prompts),
                   "capture_reference.py": sha256(Path(__file__)), "modeling_muse_glimmer.py": sha256(source),
                   "tokenizer.json": sha256(model_dir / "tokenizer.json"),
                   "chat_template.jinja": sha256(model_dir / "chat_template.jinja")},
        "gates_inputs": {"margin_floor_t2": 1.0, "margin_ceiling_t3": 0.5},
        "chat": record["chat"], "image": record["image"], "lens": record["lens"],
        "timings": {k: round(v, 1) for k, v in timings.items()},
        "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "paths": {"model_dir": str(model_dir), "out_dir": str(out)},
    }
    (out / "capture.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "DONE").write_text("ok\n")
    log("capture written: %s (%.0f s, max rss %.1f GiB)" % (capture.name, timings["total_s"], meta["max_rss_bytes"] / 2**30))


if __name__ == "__main__":
    main()
