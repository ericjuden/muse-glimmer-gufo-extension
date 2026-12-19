# Vendored Gufo K-quant kernels

Source: Gufo v0.41.0, commit `06aea4c2a05a199eb053e10a14ec6ee4b858673f`,
MIT (`LICENSE` in this directory, copied unchanged from the Gufo tree). These
files are vendored, not linked: the Qwen family kernels are not part of
Gufo's promised `<gufo/ext/...>` API. Every file starts with a header naming
its source path, the revision and what changed.

| File here | Gufo source | Cut to |
| --- | --- | --- |
| `attention_q4.hpp` | Local MIT addition | Pointers and geometry for dispatching Q, gate, K and V together |
| `quant_blocks.hpp` | `src/families/qwen/hip_common/quant_ops.hpp` (block layouts, scale unpacking, `DecodeQuantSub16`, `QuantRowBytes`, `QuantBlockElement`) | Q8_0, Q4_K, Q5_K, Q6_K; host and device compilable, plus the local HIP-only compact reader |
| `quant_ops.hpp` | the same file (`QuantWarpSub16Dot`, `QuantWarpBlockDot`) | the four formats; device only |
| `small_batch_gemm.hpp` | `src/families/qwen/kernels/small_batch_gemm.hpp` (reductions, tile barrier, `SmallBatchKQuantExactFp32GEMMKernel`) | the K-quant FP32 kernel only |
| `small_batch_quant16_wave64.{hpp,hip}` | `src/families/qwen/kernels/small_batch_quant16_wave64.{hpp,hip}` | generic schedule (`DistributedOutput` false) and verified uniform Q4_K schedules, one or four groups, local paired SwiGLU for compact layers, no ragged variant; Q6_K and Q8_0 instantiated besides Q4_K and Q5_K |
| `small_batch_rows_wave64.{hpp,hip}` (package M4) | the batch-4, batch-5, batch-8 and batch-9 block shapes of `src/families/qwen/kernels/small_batch_wave64.hip` (`Launch<Type, Batch>`), and the Q6_K batch-4 shape of the Linux table in `verify_gemm_27b.hip` | widths 4 and 8 for all types, 5 and 9 for Q4_K, one token group, local paired SwiGLU for compact layers, no ragged variant; the donor's shape predicates (written for Qwen3.8-27B) restated for this model (a contraction of k >= 2m takes the FFN-down shape, 65536 output rows or more the head shape); Q8_0 at this repository's sixteen-row shape; the generic shape table is plain C++ for the CPU mirror. The local uniform Q4_K schedules are described below |
| `gemv.hpp` | declarations from `src/families/qwen/kernels/ops/gemm.hpp` | `LaunchQ8KBlockGEMV`, `LaunchGEMV` |
| `gemv_quant.hip` | `src/families/qwen/kernels/gemv_quant.hip` | the four formats |
| `gemv.hip` | `src/families/qwen/kernels/gemv.hip` | F32 dense GEMV and the quant route; no GEMM route table, no telemetry |
| `ggml_dequant.{hpp,cpp}` | `src/runtime/quant/ggml_dequant.{hpp,cpp}` | Q4_K, Q5_K, Q6_K, Q8_0 and the half conversion. Used by tests and by the HIP provider to unpack vision projector weights when `MUSE_GLIMMER_GGUF_IMAGE_INPUT` is on (the default). |

The F32 type stays in the type mirror (`GgmlType::kF32`) and in `LaunchGEMV`
(the dense GEMV); the engine itself runs every matrix through the
sixteen-row kernel and keeps F32 tensors for the norm weights only.

The K-quant dots and reductions follow Gufo except for the Q8_0 GEMV
updated in muse_glimmer 0.4.0. The donor
reduces each 32-value Q8_0 block across the warp (lane = element), the
sixteen-row kernel walks 16-value sub-blocks per lane; on the device the two
gave other bits for every Q8_0 class of the UD-Q5_K_XL and UD-Q6_K_XL files.
Decoding runs the GEMV and drafted rounds verify with the sixteen-row kernel,
so the GEMV's Q8_0 branch now takes the kernel's order
(`QuantWarpSub16SymmetricDot` in `quant_ops.hpp`, one row per warp in
`gemv_quant.hip`). The CPU mirror test checks that both orders agree for all
four formats; `muse_glimmer.gpu.q4_kernels` checks the device bits.
The namespace is `muse_glimmer::gufo_kernels` (the oracle:
`muse_glimmer::gufo_quant`), so nothing here can collide with the symbols of
the Gufo library the provider is loaded into.

## Compile options

From Gufo `src/families/qwen/kernels/CMakeLists.txt` at the same revision:

- `small_batch_quant16_wave64.hip`: `-mwavefrontsize64 -gline-tables-only
  -Xarch_device -mllvm=-amdgpu-sched-strategy=iterative-ilp` (wave64, the
  iterative-ILP scheduler, line tables only: full debug information crashes
  the register allocator there).
- `small_batch_rows_wave64.hip`: `-mwavefrontsize64` only, the donor's
  option for `small_batch_wave64.hip` (the donor keeps the iterative-ILP
  scheduler for the sixteen-row file: "other widths regress").
- `gemv_quant.hip`, `gemv.hip`: no extra option (wave32, the compiler's
  default floating-point contraction), like the other Qwen kernels.
- `ggml_dequant.cpp` and the CPU mirror test: `-ffp-contract=off`.

`extension.cmake` (blocks "Q2 (muse-q4-engine)" and "M4 (verify)") also adds
`-fhip-fp32-correctly-rounded-divide-sqrt` to both wave64 sources for the
paired SwiGLU division. The engine's own device code (`src/muse_glimmer/gguf/hip/`) is compiled with
`-ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt` as the BF16
engine is. The local `UniformQ4Gemv` in `gguf_ops.hip` restores
`#pragma clang fp contract(on)` inside that function alone, so the dot and
offset calculation follow the vendored single-row arithmetic.

## Uniform 1.5 target matrices

A Muse-Glimmer 1.5 target with all 418 matrices in Q4_K gets a one-time
device scan. The loader checks finite FP16 parameters and eight matching
scale and minimum pairs per block. The scale multiplier can differ from
one. This permits a shorter scale decode for selected FP32 schedules. The
DFlash-2 drafter checks its 36 Q4_K matrices separately. The generic decoder
remains available for nonuniform layouts and mixed or older models.

The [compact FP32 path](../../docs/INT4.md#compact-fp32-layer-matrices)
keeps the existing stride. `DecodeCompactQ4` reads each 16-code packet
with a 32-bit vector index, then reads the matching pair of FP32 factors.
The original file, embedding and shared output head retain the GGUF layout.
The in-place transformation and single-row product live in the extension.
The two wave64 launchers instantiate the updated kernel with the same
compiler options as their canonical counterparts.

| Verified Q4_K path | Rows of input | 32-lane groups per block | Output rows per group | Tiles per stage | Input rows per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 4 | 8 | 4 | 2 | 1 |
| Compact | 5 | 8 | 4 | 1 | 5 |
| Compact or canonical | 8 | 8 | 4 | 1 | 8 |
| Compact | 9 | 16 | 4 | 1 | 9 |
| Canonical | 9 | 8 | 4 | 1 | 9 |
| Compact or canonical | 16 | 8 | 6 | 1 | 1 |

Widths 5, 8, 9 and 16 above distribute output columns over lanes and
use complete 512-column tiles. The four-row schedule keeps the tail
mask for its two-tile stage. A canonical matrix with a partial tile takes
the generic route. A compact matrix requires all tiles to be complete
and a matching reader. Invalid combinations fail before dispatch.
These schedules preserve the sequential 16-term dots and descending
butterfly reduction. The local schedules were selected on gfx1151 using
the [pinned Unsloth target](../../docs/UNSLOTH.md). The Qwen source
revision at the top of this file remains the donor for these templates.

### Grouped attention inputs

The local `AttentionQ4` launch uses the existing compact reader. A
workgroup selects one of four independent pairs of input weights and
output pointers. The normalized input stays shared. Each matrix has its
own tail, including the last 16 rows in a 48-row workgroup. The
grouped launch uses the shapes above with two exceptions. Width four
uses 16 logical groups and width nine uses eight. The synthetic test
checks all six grouped widths, including partially filled batches,
separate output offsets, poisoned guard regions and invalid layouts.

### Paired FFN projections

The local `CompactSwiGLU` launcher adapts the Qwen template’s fused
epilogue to the two separately allocated 19,968 × 6,656 gate and up
matrices. Each logical warp computes two or three channels for each
matrix. The first half of its accumulators holds the gate and the
second half holds the corresponding up values. All six physical
widths use distributed output. A 64-row prefill chunk uses four
groups of sixteen. Each channel uses the standalone kernel’s
`(gate / (1 + expf(-gate))) * up` so division rounds before multiplication.

Single-token decoding, partial prefill chunks above sixteen rows, stage
timers and noncompact weights retain the separate projections. With a
1.5 INT4 file, `muse_glimmer.gpu.q4_kernels` compares the output bits
for both paths at all six widths on the first layer. The reported times
average two medians per path, with five warm HIP event samples per median
in separate, fused, fused, separate order.

## The narrow widths (package M4)

A DFlash round with four or eight proposals also verifies the anchor.
The generic Q4_K route uses the donor’s five- and nine-row schedules.
A mixed-quant model can still pad its other formats to eight or sixteen.
The profile counts verify forward projections by actual launch width.

Every block shape of `SmallBatchKQuantExactFp32GEMMKernel` gives an output
the same accumulation order: a lane walks its sub-blocks l, l + 32, ...
whatever the tiles per stage, the token step only groups independent dots,
the compact staging permutes storage only, and the column-distributed
reduction keeps the descending butterfly of the wave reduction. Both donor
files say the shapes are bit-identical to the full-width launch;
`muse_glimmer.gguf_kquant_cpu` mirrors the loop nest of each generic shape and
the sixteen-row shape on the host, and `muse_glimmer.gpu.q4_kernels` compares
the device bits ("narrow bits same" per class and width). The engine and the
drafter use the widths only with `narrow_rows` on
(`gguf_plan::kNarrowRowsDefault` is on).

The donor's `verify_gemm_27b.hip` table is wave32 and tuned to Qwen3.8-27B's
attention shapes; the wave64 table of `small_batch_wave64.hip` is the one the
donor's own batch-4 and batch-8 route launches on this hardware, so it is
the one taken (only its missing Q6_K batch-4 entry comes from the wave32
table, at the same 32 logical lanes).

## Re-vendoring

Take the same files from the new Gufo revision, apply the cuts above, keep
the headers' "Changes" lists current, and run `muse_glimmer.gguf_kquant_cpu`
(CPU) and `muse_glimmer.gpu.q4_kernels` (device) before using the result.
