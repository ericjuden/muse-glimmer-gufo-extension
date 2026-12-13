# Status

Labels: written / compiled / cpu-tested / measured / assumed. Nothing here is
measured on a device yet. "cpu-tested" below was run on the compute host on the
CPU (HIP and ROCm devices hidden) at the commit named in the results file.

## Package P1 (scaffold)

| Item | State |
| --- | --- |
| `extension.json`, `models.lock.json` (`tools/models/lock.py --check` passes) | written |
| `src/muse_glimmer/config.*` (every field of config.json and generation_config.json; unknown keys refused) | written, compiled, cpu-tested (`muse_glimmer.config`: official config accepted, 39 config and 5 generation mutations refused) |
| `src/muse_glimmer/safetensors.*`, `model_files.*` (1,436-tensor inventory: 627 text, 806 vision tower, 3 adapter/projection; BF16; shapes; shard and absolute offset; header-only reads) | written, compiled, cpu-tested (`muse_glimmer.weight_map`: committed index and the real shard headers map completely, mutations refused, sparse-file directory discovery) |
| `muse_glimmer.weight_map_real` (real model directory, `GUFO_MUSE_GLIMMER_MODEL`) | written; exits 77 (skipped) when unset |
| `src/muse_glimmer/engine.hpp` (HIP-free engine interface, tap contract) | written, compiled (header only, no implementation yet) |
| `extension.cmake` (ROCm configure checks, targets for P1; delimited blocks for P2-P7) | written, compiled |
| `src/muse_glimmer/provider.cpp` | scaffold: declares the provider; the text provider is added by P5 |
| `tools/dev/check.sh lint | configure | syntax` | written |

## Model facts used (config.json at revision 1297fd7d)

52 text layers `[sliding x3, full]`, hidden 6656, 32 x 128 query heads, 2 KV
heads, MLP 19968, window 2048, RoPE theta 500000 on sliding layers and none on
full layers, post-norm eps 1e-8, QK scale 3.87, output multiplier
0.19611613513818404, softcap 20, vocab 202048. Vision: 50 layers, hidden 1536.
Text tensors per layer: 12 (the q/k norms are weightless, so no q_norm or
k_norm tensor exists; the plan's "13" counted a tensor that is not in the
checkpoint). Total parameters 29,776,626,688 (59,553,253,376 bytes BF16).

The vision patch embedding is a `[1536, 1176]` matrix (3 x 2 x 14 x 14 flattened
patch, a linear layer, not a convolution); the position table is `[1024, 1536]`.

## Conventions for later packages

- Add targets inside your own delimited block of `extension.cmake` and your
  own entries in `extension.json` `targets`/`tests` (JSON has no comments, so
  keep entries grouped by package and in package order).
- `muse_glimmer::ModelFiles` reads headers only; weights are read by bounded
  `pread` on `TensorLocation::offset` and `bytes` of `shard_paths()[shard]`.
- Engine taps: layer `l` is `hidden_states[l + 1]`; see `engine.hpp`.

## Deviations from the plan

The real-shard check is a second ctest (`muse_glimmer.weight_map_real`) so the
offline weight-map test reports pass, not skipped. Also: tap requests live in
`AppendOptions`; unknown config keys are refused; each text layer has 12
tensors (not 13).

SDK route (`gufo extension install`, empty store and HOME): module built,
`Installed muse_glimmer 0.1.0`. In-tree configure and build of all four
targets: ok. `tools/dev/check.sh lint`, `configure`, `syntax`: ok.

## Package P6 (image input)

Labels as above. No HIP code ran in this round: "compiled" for device code
means built for gfx1151, nothing more.

| Item | State |
| --- | --- |
| `vision/image.*`: decode through `<gufo/ext/image.hpp>`, smart_resize (CPython set-order ties), torch uint8 antialiased Lanczos-3, fused rescale/normalise, patchify, grid, image tokens; strict `processor_config.json` check | written, compiled, cpu-tested (`muse_glimmer.image`: 8 sizes including non-square, non-multiples of 28, gray, RGBA, an enlargement and the 4,096-token cap; pixel_values bit-identical to transformers 5.17.0 in 8/8, so V1 measured max abs 0; resized images bit-identical; 6,603 smart_resize sizes and 60 resize shapes identical; 12 config mutations refused) |
| `vision/image_prompt.*`: `<|patch|>` expansion to `<|image_start|>` n x `<|patch|>` `<|image_end|>`, feature rows per Append slice; video and pre-framed prompts refused | written, compiled, cpu-tested (`muse_glimmer.image`) |
| `vision/geometry.*`, `vision/plan.*` (window order, 2-D RoPE positions and tables, position-table taps, 2 x 2 merge order) | written, compiled, cpu-tested through the reference (`muse_glimmer.vision_reference_tiny`) |
| `vision/weights.*`: vision tensor names, shapes and BF16 checks; bounded `pread` reader (16 MiB chunks) | written, compiled, cpu-tested (tiny fixture; refuses a wrong shape) |
| `tests/vision/vision_reference.*`: test-only FP32 CPU reference of tower, adapter, projection and feature norm (never in a shipped target) | written, compiled, cpu-tested (`muse_glimmer.vision_reference_tiny`: 3 cases, every stage within rel L2 4.7e-7 of the FP32 torch capture, gate 1e-5; negative controls detected: window attention off 0.52, unflipped RoPE axes 0.32; the RoPE "+ 1" offset changes nothing, 4.5e-7, as RoPE is relative) |
| `vision/vision_ops.{hip,hpp}`, `vision/vision.{hip,hpp}`: BF16 tower on the device from shard 1 (adapter and projection from shard 2), uploaded once by bounded `pread`, FP32 rows out | written, compiled (gfx1151); not executed |
| `vision/session_hook.cpp`: P5's `CreateImageHook` (lazy tower upload on the first image request) | written; compiled in a scratch merge with wp/runner ad95892 (not pushed): with the switch on the provider links `session_hook.cpp` and not `image_hook_none.cpp`, with it off the reverse; both build |
| `muse_glimmer.gpu.vision_tiny` (device vs the tiny FP32 capture), `muse_glimmer.gpu.vision` (V1, V2 on the real model and P2's capture), `muse_glimmer.gpu.vision_v3` (16 greedy ids through the engine) | written, compiled; not run. V3 additionally needs `-DMUSE_GLIMMER_GPU_VISION_ENGINE=ON` and the engine (P4/P8); until then it exits 77 |
| Switch `MUSE_GLIMMER_IMAGE_INPUT` (docs/RECIPES.md, "Text-only build") | compiled both ways: provider and text targets build with it on (7 vision objects in the provider) and off (none) |
| Resize filter and size rule (docs/MODEL-CONTRACTS.md, "Vision input") | read from the processor source and measured against it (goldens) |

Assumed, to be measured on the hardware round: the device tower's error
against the BF16 torch reference (gate: tiny rel L2 <= max(2 x torch BF16
error, 2e-2); V2 rel L2 <= 5e-2 on the real model); V3; the upload time and
the device memory of the tower (3.84 GB of BF16 weights plus 1.6 GB of
scratch at the 4,096-token cap, computed from the shapes, not measured).

CPU acceptance (compute host, `ref.lock`, runtime-test, HIP/ROCm devices
hidden), ctest: `muse_glimmer.config`, `muse_glimmer.weight_map`,
`muse_glimmer.image` (94/94 checks) and `muse_glimmer.vision_reference_tiny`
(32/32 checks) passed. The tiny fixture regenerated under the lock has the
committed hashes (deterministic). `tools/dev/check.sh lint`: ok.
