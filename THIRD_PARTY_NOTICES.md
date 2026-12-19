# Third-party notices

This extension's own code is licensed under MIT (`LICENSE`). Some files are
adapted from Apache-2.0 sources (below) and keep a header naming their donor;
the Apache-2.0 text is retained in `third_party/`. Model weights stay
separately distributed by Meta under Apache-2.0; this repository contains no
weights.

Combined declared licence expression: `MIT AND Apache-2.0 AND BSD-3-Clause`.

## Donor code

| Project | Used for | Licence | Revision | Source |
| --- | --- | --- | --- | --- |
| hy-memory-gufo-extension | Safetensors loader and model-file discovery (`model_files.*`, `safetensors.*`), the tensor view (`tensor.hpp`), the loader test structure; P4: the BF16 device primitives and hipBLASLt GEMM/attention plans (`hip/native_ops.*`, including the 0.1.1 one-query repeated-value PV), `hip/launch_geometry.hpp`, the per-layer weight owner and upload drain (`hip/device_model.*`), the decoder call sequence (`hip/engine_hip.hip`); later: session and runner structure | Apache-2.0 upstream (file headers say "adapted ... from the Apache-2.0 Granite extension"); the same author's own work, licensed here under MIT | `8f420caeadf1fde50fc90b9438e0e11a84f7713b` | [mecattaf/hy-memory-gufo-extension](https://github.com/mecattaf/hy-memory-gufo-extension) |
| unlimited-svg-gufo-extension | `tools/dev/check.sh`, `.clang-format`, `docs/RELEASING.md` conventions; P4: strict-FP compile settings of the device code and the dense layer order (`hip/native_ops.hip`, `hip/engine_hip.hip`), the unmapped-upload rule (`hip/device_model.*`); the vision tower structure (`src/muse_glimmer/vision/vision.{hip,hpp}`, `vision_ops.{hip,hpp}`: weights uploaded once, scratch reused, one stream, simple kernels beside library GEMMs; the code is new) | MIT (same author) | `8770ca92` | [mecattaf/unlimited-svg-gufo-extension](https://github.com/mecattaf/unlimited-svg-gufo-extension) |
| gemmascope-gufo-extension | P4: tap-sink design (requested layers only, FP32 rows, one synchronisation per tapped layer) in `hip/engine_hip.hip`, the structure of `docs/HARDWARE.md`; written here, no code copied (its attention file is third-party MIT code and was not used) | MIT (same author) | `c4443ed` | [mecattaf/gemmascope-gufo-extension](https://github.com/mecattaf/gemmascope-gufo-extension) |
| hy-memory-gufo-extension (tokenizer bridge) | `src/muse_glimmer/tokenizer.{hpp,cpp}`, `tokenizer_bridge.h`, `tokenizer-rs/` (Rust C ABI over HF tokenizers and MiniJinja, `Cargo.lock`), `tests/tokenizer_test.cpp`, `tools/reference/capture_tokenizer.py` | Apache-2.0 upstream; same author | `8f420cae` | [mecattaf/hy-memory-gufo-extension](https://github.com/mecattaf/hy-memory-gufo-extension) |
| Rust crates of `tokenizer-rs` | `tokenizers` 0.23.1 (Apache-2.0), `minijinja` and `minijinja-contrib` 2.12.0 (Apache-2.0), `serde_json` 1.0.145 (MIT OR Apache-2.0) and their locked dependency tree in `Cargo.lock` | permissive (per crate; see each crate's own licence in the crates.io source) | locked in `src/muse_glimmer/tokenizer-rs/Cargo.lock` | fetched at build time with `cargo fetch --locked`; not vendored |
| PyTorch | RMS normalisation reduction order; numerical behaviour matched, not code: CPU torch rounding points (BF16 casts, `rsqrt`/`pow(-0.5)` as `1/sqrt`, softmax `exp(x - max) * (1 / sum)`), checked against `tests/fixtures/engine_tables.safetensors`; the uint8 antialiased Lanczos resize of `aten/src/ATen/native/cpu/UpSampleKernel.cpp` v2.14.1, reimplemented from its behaviour in `src/muse_glimmer/vision/image.cpp` (no code copied) | BSD-3-Clause | 2.14.1 | [pytorch/pytorch](https://github.com/pytorch/pytorch) |
| granite-gufo-extension | Origin of the loader and runner scaffolding via hy-memory; the torchvision-path two-pass uint8 resize with int16 coefficients (`src/muse_glimmer/vision/image.cpp`, bicubic there, Lanczos-3 here) and the image prompt context (`vision/session_hook.cpp`) at `bbb2157d` | Apache-2.0 upstream; same author | via hy-memory | [mecattaf/granite-gufo-extension](https://github.com/mecattaf/granite-gufo-extension) |
| qwen38-jlens-gufo-extension | The torch zip and restricted pickle reader of the lens file (`src/muse_glimmer/lens/pt_reader.*`, `half.hpp`); namespace and one accessor changed | Apache-2.0 (same author; relicensed MIT here with this header, the file headers keep "Apache-2.0") | `19012d1` (branch `jlens-core`) | [mecattaf/qwen38-jlens-gufo-extension](https://github.com/mecattaf/qwen38-jlens-gufo-extension) |
| Gufo (vendored kernels, release 0.3.0) | `third_party/gufo-qwen-kernels/`: the K-quant block decode and `QuantWarpBlockDot` (`hip_common/quant_ops.hpp`), the exact sixteen-row K-quant GEMM (`kernels/small_batch_gemm.hpp`, `small_batch_quant16_wave64.*`), its batch-4, batch-5, batch-8 and batch-9 block shapes (`kernels/small_batch_wave64.hip`, one shape of `kernels/verify_gemm_27b.hip`; `small_batch_rows_wave64.*`, package M4), the quant and dense GEMVs (`kernels/gemv_quant.hip`, `gemv.hip`), cut to F32, Q4_K, Q5_K, Q6_K and Q8_0; the compact Q4_K reader and verified 1.5 launch schedules are local additions. Test only: the CPU dequantizer `src/runtime/quant/ggml_dequant.*` (Q4_K, Q5_K, Q6_K, Q8_0). Each file names its source and changes; `third_party/gufo-qwen-kernels/README.md` lists the cuts and the compile options | MIT | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` (v0.41.0) | Gufo |
| llama.cpp | Release 0.3.0: the specification of the GGUF graph (`src/models/muse-glimmer.cpp`, `src/llama-model.cpp`, `src/llama-hparams.*`, `ggml/src/ggml-cpu/ops.cpp` RoPE cache) and of the K-quant block formats (`ggml/src/ggml-quants.c`, transcribed in `tests/gguf_kquant_cpu_test.cpp` as a test specification); `docs/MODEL-CONTRACTS.md` cites file and line. No code is copied into a provider source | MIT | tag `b11719` (`5aeac37a3`) | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| medgemma-gufo-extension | Release 0.3.0, test role only: `tools/reference/llama_capture.cpp` adapts the eval-callback trace and the batch loop of `tools/llama_logits.cpp` (new output format, greedy loop, margins). Not part of a provider | MIT (same author) | the 2026-12 development tree | [mecattaf/medgemma-gufo-extension](https://github.com/mecattaf/medgemma-gufo-extension) |

Donor file headers were checked on 2026-12-13. The adapted P1 files carry the
Granite/hy-memory Apache-2.0 wording, which is why `Apache-2.0` is part of the
expression even though the same author's own work is relicensed MIT here
(unlimited_svg declares `MIT AND BSD-3-Clause` on the same basis; this
extension keeps the Apache-2.0 term because the headers say so).

| Licence text | Projects |
| --- | --- |
| [LICENSE](LICENSE) | this extension (MIT) |
| [third_party/hymemory-granite-LICENSE-Apache-2.0](third_party/hymemory-granite-LICENSE-Apache-2.0) | hy-memory and granite donor files (Apache-2.0) |
| [third_party/pytorch-LICENSE](third_party/pytorch-LICENSE) | PyTorch (BSD-3-Clause) |
| [third_party/gufo-qwen-kernels/LICENSE](third_party/gufo-qwen-kernels/LICENSE) | the vendored Gufo kernels (MIT; installed as `gufo-qwen-kernels-LICENSE`) |

| [third_party/gufo-LICENSE-MIT](third_party/gufo-LICENSE-MIT) | Gufo v0.41.0 (MIT): the licence of the vendored kernels and of the one CPU dequantizer (the same text as `third_party/gufo-qwen-kernels/LICENSE`; this copy is the one the manifest lists, since two files named LICENSE cannot be installed side by side) |

The Transformers `muse_glimmer` implementation (Apache-2.0) is the numerical
specification; no code is copied from it.

The Jacobian-lens read-out (release 0.2.0) follows the behaviour of `hijohnnylin/neuronpedia` @
`7724688596eb734a0662f911bf183151a5c66b2f` (`utils/neuronpedia-utils/neuronpedia_utils/jlens/`) and
`anthropics/jacobian-lens` (both Apache-2.0): which activation is `h_l`, the product orientation, the unembed dtype,
the fitted positions and the file format were read there (`docs/LENS.md` section 2); **no code was copied from
either**. The lens weights `eyes-ml/Muse-Glimmer-30B_jacobian-lens` @ `71d8434fbd38c8b5d70e1ff1ff2095d5da926c34` are
Apache-2.0 (card `license: apache-2.0`; the repository's `LICENSE` is 11,342 bytes and is installed with the lens).
The repository contains no lens weights; the test fixtures are tiny random matrices written by `torch.save`.

Gufo is distributed separately under its own MIT licence. HIP, hipBLAS and
hipBLASLt come from the host ROCm installation and are found by the Gufo SDK's
HIP build; `extension.cmake` stops at configure if `hip::host`,
`roc::hipblas` or `roc::hipblaslt` is missing.

## Model licence check

At the pinned revision `1297fd7dfeac4598948a5d15886968435c81c2b7`,
`meta-models/Muse-Glimmer-30B/LICENSE` is 11,358 bytes with SHA-256
`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`
(pinned in `models.lock.json` and installed with the weights). That hash is the
unmodified Apache License 2.0 text. The model card declares
`license: apache-2.0`, so `extension.json` lists `apache-2.0`. The repository
also ships `USAGE_POLICY.md` (5,230 bytes, SHA-256
`98a14dab9fd97de1666dc8589d399efab1e7fc3ba4e6230d037d6637ba9481d3`), a usage
policy from the model's publisher; it is installed with the weights and is not
part of the licence grant checked here. Checked 2026-12-13.
