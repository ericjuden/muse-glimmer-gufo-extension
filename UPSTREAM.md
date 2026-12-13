# Source provenance

Gufo 0.41.0 (API 0.3.76, commit `06aea4c2a05a199eb053e10a14ec6ee4b858673f`)
supplies the public extension API. This extension includes Gufo only through
`<gufo/ext/...>` headers and declares `api_version >= 0.3.76`.

Adapted files, all by the same author:

- `src/muse_glimmer/model_files.*`, `safetensors.*`, `tensor.hpp`: adapted and
  modified from `mecattaf/hy-memory-gufo-extension` at
  `8f420caeadf1fde50fc90b9438e0e11a84f7713b` (v0.1.2, Apache-2.0), itself from
  `mecattaf/granite-gufo-extension`. Changes: Muse-Glimmer tensor roles and
  shapes for all 1,436 tensors, header-only reads (shards are never mapped
  whole), index/shard cross-checks.
- `tools/dev/check.sh`, `.clang-format`: from
  `mecattaf/unlimited-svg-gufo-extension` at `8770ca92` (MIT).
- `src/muse_glimmer/vision/vision.{hip,hpp}`, `vision_ops.{hip,hpp}`: structure
  from `mecattaf/unlimited-svg-gufo-extension` at `8770ca92`
  (`src/unlimited_svg/vision.{hip,hpp}`, `vision_ops.{hip,hpp}`, MIT); the code
  is new. Changes: Muse-Glimmer's
  tower (learned position table resampled bilinearly, 448-pixel window
  attention with full layers every fourth and last, axial 2-D RoPE, 2 x 2
  merge, two-layer GELU adapter, projection and weightless RMS norm), its own
  kernels on hipBLAS instead of the text engine's ops, bounded `pread`
  upload.
- `src/muse_glimmer/vision/image.{hpp,cpp}`: the two-pass uint8 resize with
  int16 coefficients follows the torchvision path of
  `mecattaf/granite-gufo-extension` at `bbb2157d` (`src/granite/image.cpp`,
  Apache-2.0, same author; MIT here) and decodes through Gufo's public
  `<gufo/ext/image.hpp>` as granite does. Changes: Lanczos-3 instead of
  bicubic, the processor's size rule, normalisation and patch layout. No
  Pillow code is used.
- `src/muse_glimmer/vision/session_hook.cpp`: the image prompt context
  (placeholder ids plus FP32 rows) follows granite `bbb2157d`.

Reference implementation (specification only, no code copied):
`transformers` 5.17.0, `models/muse_glimmer/modeling_muse_glimmer.py`, and for
image input `image_processing_muse_glimmer.py`, `processing_muse_glimmer.py`,
`vision_utils.py`, `modeling_rope_utils.py`; PyTorch 2.14.1
`aten/src/ATen/native/cpu/UpSampleKernel.cpp` (the uint8 antialiased Lanczos
resize, reimplemented from its behaviour).

The model files are immutable inputs pinned by revision and hash in
`models.lock.json`; none are copied into this repository. Test fixtures are
the pinned `config.json`, `generation_config.json`, `processor_config.json`,
`model.safetensors.index.json` and the two safetensors headers; hashes and
sources are in `tests/fixtures/PROVENANCE.md`, which also records how the
generated vision fixtures (`tests/fixtures/vision/`, `tests/fixtures/tiny/vision_*`)
were made.
