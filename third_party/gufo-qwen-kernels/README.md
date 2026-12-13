# Vendored Gufo K-quant kernels

Source: Gufo v0.41.0, commit `06aea4c2a05a199eb053e10a14ec6ee4b858673f`,
MIT (`LICENSE` in this directory, copied unchanged from the Gufo tree). These
files are vendored, not linked: the Qwen family kernels are not part of
Gufo's promised `<gufo/ext/...>` API. Every file starts with a header naming
its source path, the revision and what changed.

| File here | Gufo source | Cut to |
| --- | --- | --- |
| `quant_blocks.hpp` | `src/families/qwen/hip_common/quant_ops.hpp` (block layouts, scale unpacking, `DecodeQuantSub16`, `QuantRowBytes`, `QuantBlockElement`) | Q8_0, Q4_K, Q5_K, Q6_K; host and device compilable |
| `quant_ops.hpp` | the same file (`QuantWarpSub16Dot`, `QuantWarpBlockDot`) | the four formats; device only |
| `small_batch_gemm.hpp` | `src/families/qwen/kernels/small_batch_gemm.hpp` (reductions, tile barrier, `SmallBatchKQuantExactFp32GEMMKernel`) | the K-quant FP32 kernel only |
| `small_batch_quant16_wave64.{hpp,hip}` | `src/families/qwen/kernels/small_batch_quant16_wave64.{hpp,hip}` | one schedule (`DistributedOutput` false), one or four groups, no ragged or SwiGLU variant; Q6_K and Q8_0 instantiated besides Q4_K and Q5_K |
| `gemv.hpp` | declarations from `src/families/qwen/kernels/ops/gemm.hpp` | `LaunchQ8KBlockGEMV`, `LaunchGEMV` |
| `gemv_quant.hip` | `src/families/qwen/kernels/gemv_quant.hip` | the four formats; Q8_0 rows go through the K-quants' sixteen-element route (one change, below) |
| `gemv.hip` | `src/families/qwen/kernels/gemv.hip` | F32 dense GEMV and the quant route; no GEMM route table, no telemetry |
| `ggml_dequant.{hpp,cpp}` | `src/runtime/quant/ggml_dequant.{hpp,cpp}` | **test only**: Q4_K, Q5_K, Q6_K, Q8_0 and the half conversion; never a provider source |

The F32 type stays in the type mirror (`GgmlType::kF32`) and in `LaunchGEMV`
(the dense GEMV); the engine itself runs every matrix through the
sixteen-row kernel and keeps F32 tensors for the norm weights only.

Arithmetic, accumulation order and reductions are unchanged in every kernel,
with one exception since 0.3.1: `LaunchQ8KBlockGEMV` sends Q8_0 to a new
`Q8_0Sub16GEMVKernel`, which is the donor's K-quant GEMV route
(`QuantWarpSub16Dot`) with the Q8_0 decode. The donor's Q8_0 GEMV reduces each
32-value block across the warp first; on the device its results differed in
the last bits from the sixteen-row kernel on every Q8_0 class of the
UD-Q5_K_XL and UD-Q6_K_XL files, while every K-quant class gave equal bits
(`muse_glimmer.gpu.q4_kernels`). With the change, a decoded row has the bits
of a prefilled or verified row for every format, which is what drafted and
undrafted decoding and prefix reuse rely on.
The namespace is `muse_glimmer::gufo_kernels` (the oracle:
`muse_glimmer::gufo_quant`), so nothing here can collide with the symbols of
the Gufo library the provider is loaded into.

## Compile options (the donor's, per file)

From Gufo `src/families/qwen/kernels/CMakeLists.txt` at the same revision:

- `small_batch_quant16_wave64.hip`: `-mwavefrontsize64 -gline-tables-only
  -Xarch_device -mllvm=-amdgpu-sched-strategy=iterative-ilp` (wave64, the
  iterative-ILP scheduler, line tables only: full debug information crashes
  the register allocator there).
- `gemv_quant.hip`, `gemv.hip`: no extra option (wave32, the compiler's
  default floating-point contraction), like the other Qwen kernels.
- `ggml_dequant.cpp` and the CPU mirror test: `-ffp-contract=off`.

`extension.cmake` (block "Q2 (muse-q4-engine)") sets exactly these. The
engine's own device code (`src/muse_glimmer/gguf/hip/`) is compiled with
`-ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt` as the BF16
engine is.

## Re-vendoring

Take the same files from the new Gufo revision, apply the cuts above, keep
the headers' "Changes" lists current, and run `muse_glimmer.gguf_kquant_cpu`
(CPU) and `muse_glimmer.gpu.q4_kernels` (device) before using the result.
