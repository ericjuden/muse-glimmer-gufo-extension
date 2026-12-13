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
- `src/muse_glimmer/runner.*`, `session.*`, `generation.*`, `provider.cpp`,
  `tokenizer.hpp`, `tools/serving_check.py`, `tests/session_test.cpp`:
  structure adapted and modified from `mecattaf/hy-memory-gufo-extension` at
  `8f420caeadf1fde50fc90b9438e0e11a84f7713b` (`runner.*`, `session.*`,
  `provider.cpp`, `tokenizer.hpp`, `tools/serving_check.py`, Apache-2.0); the
  image prompt context follows `mecattaf/granite-gufo-extension` at
  `bbb2157d` (`runner.cpp`, Apache-2.0). Changes: the device calls go through
  `muse_glimmer::Engine`; prefix reuse by truncation replaces restored cache
  rows; the host's sampler and the model's own sampling defaults; the serving
  check no longer needs the Gufo bench harness.
- `tools/dev/check.sh`, `.clang-format`: from
  `mecattaf/unlimited-svg-gufo-extension` at `8770ca92` (MIT).

Reference implementation (specification only, no code copied):
`transformers` 5.17.0, `models/muse_glimmer/modeling_muse_glimmer.py`.

The model files are immutable inputs pinned by revision and hash in
`models.lock.json`; none are copied into this repository. Test fixtures are
the pinned `config.json`, `generation_config.json`, `processor_config.json`,
`model.safetensors.index.json` and the two safetensors headers; hashes and
sources are in `tests/fixtures/PROVENANCE.md`.
