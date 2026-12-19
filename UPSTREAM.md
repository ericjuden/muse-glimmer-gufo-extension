# Source provenance

Extension 0.5.0 uses Gufo extension APIs 0.3.111 through 0.3.117 via
`<gufo/ext/...>` headers. See the [tested revisions](README.md#gufo-compatibility).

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
- `src/muse_glimmer/lens/pt_reader.*`, `half.hpp` (release 0.2.0): from
  `mecattaf/qwen38-jlens-gufo-extension` at `19012d1` (branch `jlens-core`, Apache-2.0, same author), the torch zip and
  restricted pickle reader. Changes: namespace `muse_glimmer::lens`, include paths, `PtArchive::EntryOffset`.
  `lens_file.*` is rewritten for both `J` layouts, the byte-range table and the expected-`d_model` check.
- `src/muse_glimmer/lens/lens_contract.*`, `lens_provider.cpp`: structure and error style from
  `mecattaf/gemmascope-gufo-extension` at `c4443ed` (`src/contract.*`, `provider.cpp`, `runner_factory.cpp`, MIT,
  same author); field names agree with `qwen38-jlens-gufo-extension`'s contract.
- `tools/dev/check.sh`, `.clang-format`: from
  `mecattaf/unlimited-svg-gufo-extension` at `8770ca92` (MIT).
- `tools/dev/intree.sh`: the in-tree build helper of the Gufo extension
  conformance run (it follows Gufo's `checked` derivation), with the Cargo
  home taken from the environment; `tools/dev/{build,cpu-tests,sdk-install}.sh`
  and the kit payloads are own work.
- `src/muse_glimmer/tokenizer.{hpp,cpp}`, `tokenizer_bridge.h`,
  `tokenizer-rs/`: adapted from `mecattaf/hy-memory-gufo-extension` at
  `8f420cae` (Apache-2.0, same author): HF tokenizers and MiniJinja behind a C
  ABI. Changes: Muse stop ids, the chat context (image placeholders, reasoning
  strength, current date), one MiniJinja syntax shim for `namespace(...)`.
- `src/muse_glimmer/hip/native_ops.*`, `launch_geometry.hpp`: adapted and
  modified from `mecattaf/hy-memory-gufo-extension` at `8f420cae`
  (`src/hymemory/native_ops.*`, `launch_geometry.hpp`). Kept: device buffer,
  BF16 elementwise kernels, hipBLASLt Linear and eager attention plans (the
  one-query repeated-value PV of hymemory 0.1.1). Changed: RMS norms (FP32,
  one rounding, centered `1 + w`, plain `w`, weightless), RoPE from host
  tables, masks by absolute key range and sliding window, FP32 softmax in
  CPU torch's order, bounded plan caches. Added: sigmoid gate, softcap,
  FP32 row softmax. Removed: MoE, layer norm, GELU.
- `src/muse_glimmer/hip/device_model.*`: the per-layer weight owner and the
  drain-before-unwind rule follow hymemory `text_internal.hpp` / `text.hip`;
  loading uses Gufo's `WeightUpload` (docs/HEADERS.md) with no mapping, as
  `mecattaf/unlimited-svg-gufo-extension` `docs/QUALITY.md` section 6 requires.
- `src/muse_glimmer/hip/engine_hip.*`: the decoder call sequence is adapted
  from hymemory `text.hip` and unlimited_svg `text.hip` (dense path); the tap
  sink follows the design of `mecattaf/gemmascope-gufo-extension` at
  `c4443ed` (`src/hip/executor.hpp`), written here.
- `src/muse_glimmer/hip/numerics.hpp`, `kv_layout.hpp`, `upload_plan.*`, the
  probe and the P4 tests: own work.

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

- `third_party/gufo-qwen-kernels/` (release 0.3.0): vendored from Gufo
  v0.41.0 at `06aea4c2a05a199eb053e10a14ec6ee4b858673f` (MIT):
  `src/families/qwen/hip_common/quant_ops.hpp`,
  `src/families/qwen/kernels/{small_batch_gemm.hpp, small_batch_quant16_wave64.hpp,
  small_batch_quant16_wave64.hip, gemv_quant.hip, gemv.hip}`, the
  declarations of `kernels/ops/gemm.hpp` they need and
  `src/runtime/quant/ggml_dequant.{hpp,cpp}`. The extension keeps F32, Q4_K,
  Q5_K, Q6_K and Q8_0 in the namespace `muse_glimmer::gufo_kernels`.
  The Q8_0 GEMV follows the batch kernel's reduction order. The extension
  adds schedules for verified uniform Muse-Glimmer 1.5 Q4_K matrices.
  A device scan rejects the shortcut unless every block has one common
  scale factor and one common minimum factor. The extension adds a
  compact layer reader, 32-bit vector addressing and specialized
  [wave64 schedules](third_party/gufo-qwen-kernels/README.md#uniform-15-target-matrices).
  They preserve the original FP32 accumulation and reduction order.
  Canonical partial tiles fall back to the generic launch. The compact
  layout, its in-place transformation and the joint Q, gate, K and V
  dispatch are local changes.
- `third_party/gufo-qwen-kernels/small_batch_rows_wave64.{hpp,hip}` uses
  the same Gufo revision's `src/families/qwen/kernels/small_batch_wave64.hip`
  and the Q6_K four-row shape from `verify_gemm_27b.hip`. The Q4_K
  five- and nine-row schedules come from its `Launch<Type, Batch>`
  specializations. The extension selects the down-projection shape for
  contractions with at least twice as many input as output channels.
  See [kernel provenance and adaptations](third_party/gufo-qwen-kernels/README.md).
- `src/muse_glimmer/gguf/` and `gguf/hip/` (release 0.3.0): own work. The
  graph follows llama.cpp tag `b11719` (`5aeac37a3`, MIT),
  `src/models/muse-glimmer.cpp` and the hparams code it uses, as a
  specification (no code copied); `docs/MODEL-CONTRACTS.md` ("GGUF graph")
  cites file and line. The engine structure follows this repository's
  `hip/engine_hip.hip`; the weight upload follows `hip/device_model.hip`.

Reference implementation of the lens (specification only, no code copied): `hijohnnylin/neuronpedia` @ `7724688`
(`neuronpedia_utils/jlens/`) and `anthropics/jacobian-lens`.

Reference implementation (specification only, no code copied):
`transformers` 5.17.0, `models/muse_glimmer/modeling_muse_glimmer.py`, and for
image input `image_processing_muse_glimmer.py`, `processing_muse_glimmer.py`,
`vision_utils.py`, `modeling_rope_utils.py`; PyTorch 2.14.1
`aten/src/ATen/native/cpu/UpSampleKernel.cpp` (the uint8 antialiased Lanczos
resize, reimplemented from its behaviour).

The model files are immutable inputs pinned by revision and hash in
`models.lock.json`; none are copied into this repository. Test fixtures are
the pinned `config.json`, `generation_config.json`, `processor_config.json`,
`model.safetensors.index.json` and the two safetensors headers, plus
`engine_tables.safetensors` (generated from CPU torch by
`tools/reference/capture_engine_tables.py`); hashes and sources are in
`tests/fixtures/PROVENANCE.md`, which also records how the generated tokenizer,
tiny-model and vision fixtures were made.

Quantized image input (release 0.3.0): `src/muse_glimmer/vision/kquant_dequant.hpp`
forwards to the one CPU dequantizer of the tree, the vendored Gufo v0.41.0
`ggml_dequant.{hpp,cpp}` (`06aea4c`, MIT; licence in
`third_party/gufo-LICENSE-MIT`), as do the test-only references
(`reference_dequant.hpp`, `draft/dflash_dequant.hpp`); the three private copies
the packages carried were dropped at integration. The GGUF header reader
(`vision/mmproj_gguf.cpp`) is written from the GGUF specification (ggml-org/ggml
`docs/gguf.md`, v3); the K-quant block layouts match llama.cpp b11719
(`ggml-quants.c`), used as specification only, no code copied. The test's
reference dequantization loops are written independently from the same
layouts.

Reference capture tool (release 0.3.0, test role, never part of a provider):
`tools/reference/llama_capture.cpp` is adapted from `tools/llama_logits.cpp` of
the author's `medgemma-gufo-extension` (same author, MIT): the eval-callback
trace of the `l_out-<n>` tensors and the `llama_batch` loop are kept, the output
format, the greedy loop and the margins are new. It links against a llama.cpp
b11719 build (MIT, `5aeac37a3`) that is built from that project's own source on
the compute host and is not distributed here.
