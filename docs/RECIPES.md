# Recipes

This file starts with the vision recipes of package P6; the integration
(P8) adds the staging, build, kit-job and serving recipes of the other
packages around them.

## Text-only build (image input off)

Image input is one CMake option in `extension.cmake` (P6 block):

```cmake
option(MUSE_GLIMMER_IMAGE_INPUT "Muse-Glimmer image input (vision tower on the GPU)" ON)
```

- In-tree build: configure with `-DMUSE_GLIMMER_IMAGE_INPUT=OFF`.
- SDK install (`gufo extension install`, which passes no CMake flags):
  change the `ON` above to `OFF` before installing.

With it off the HIP provider compiles none of `src/muse_glimmer/vision/`.
It keeps P5's `image_hook_none.cpp`, whose `CreateImageHook` returns null, so
the runner reports `supports_vision = false` and refuses a request with an
image part ("Muse-Glimmer image input is not available in this build"). The
text path is untouched: the same sources, the same tests. The vision test
targets are still built, because every target `extension.json` declares must
be defined; they never link into the provider.

With it on (the default) the provider gains the image processor, the device
tower and `vision/session_hook.cpp`, which replaces `image_hook_none.cpp`.
The tower (about 3.8 GB BF16) is uploaded on the first image request, so
text-only use of an image-enabled build holds no vision memory.

Checked: the provider and the text targets build with the option on and off
(docs/STATUS.md).

## Vision tests

CPU, no GPU visible (both read only committed fixtures):

```sh
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ctest --test-dir BUILD -L cpu -R '^muse_glimmer\.(image|vision_reference_tiny)$' --output-on-failure
```

Device (hardware round; one GPU job at a time, `RESOURCE_LOCK muse_glimmer_gpu`):

```sh
# 1. The device tower on the tiny fixture (no model needed).
ctest --test-dir BUILD -R '^muse_glimmer\.gpu\.vision_tiny$' --output-on-failure
# 2. V1 and V2 on the real model and the reference capture.
GUFO_MUSE_GLIMMER_MODEL=MODEL_DIR GUFO_MUSE_GLIMMER_REFERENCE=CAPTURE_DIR \
  ctest --test-dir BUILD -R '^muse_glimmer\.gpu\.vision$' --output-on-failure
# 3. V3 through the text engine (after integration: configure with
#    -DMUSE_GLIMMER_GPU_VISION_ENGINE=ON and link the engine; otherwise it
#    exits 77, skipped).
GUFO_MUSE_GLIMMER_MODEL=MODEL_DIR GUFO_MUSE_GLIMMER_REFERENCE=CAPTURE_DIR \
  ctest --test-dir BUILD -R '^muse_glimmer\.gpu\.vision_v3$' --output-on-failure
```

`CAPTURE_DIR` holds `capture.safetensors` from
`tools/reference/capture_reference.py` (package P2) with its image part
(`pixel_values.image`, `grid.image`, `image_features.image`, `ids.image`,
`greedy.image`, `greedy_margin.image`). Without the variables, tests 2 and 3
exit 77 (skipped); without a visible GPU all three do.

## Reference Python for the image part

`MuseGlimmerImageProcessor` is a torchvision backend: a Python with torch and
transformers but without torchvision and Pillow cannot run the image part of
the reference capture or the vision fixture generators. Build the CPU-only
environment pinned to the nixpkgs revision Gufo v0.41.0 locks:

```sh
nix build --impure --expr 'import ./tools/reference/env-vision.nix' -o SCRATCH/vision-python
```

It provides Python 3.13, torch 2.14.1, torchvision 0.29.1, Pillow 12.3.0 and
transformers 5.17.0. The goldens pin torchvision >= 0.27: older torchvision
makes the processor resize with BICUBIC instead of Lanczos
(docs/MODEL-CONTRACTS.md, "Vision input").

Regenerate the fixtures (CPU only, deterministic, a few minutes):

```sh
SCRATCH/vision-python/bin/python3 -I tools/reference/make_image_goldens.py \
  --processor-config tests/fixtures/processor_config.json --out tests/fixtures/vision
SCRATCH/vision-python/bin/python3 -I tools/reference/make_tiny_vision.py \
  --out tests/fixtures/tiny
```

Then update the hashes in `tests/fixtures/PROVENANCE.md`.
