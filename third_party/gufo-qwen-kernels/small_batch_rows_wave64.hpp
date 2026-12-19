// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE): the block shapes of
//   src/families/qwen/kernels/small_batch_wave64.hip (Launch<Type, Batch> for
//   batches 4, 5, 8 and 9: the wave64 route of LaunchBatchedQuantGEMMFp32) and
//   src/families/qwen/kernels/verify_gemm_27b.hip (the Q6_K batch-four shape
//   of its Linux table, which small_batch_wave64.hip does not have).
// Both files state that every block shape of
// SmallBatchKQuantExactFp32GEMMKernel gives the bits of the full-width launch:
// a lane walks its sub-blocks in the same order and the lanes reduce in the
// same butterfly whatever the block shape, so a shape only changes how output
// rows are spread over waves and how much activation staging a block shares.
// Changes for the Muse-Glimmer extension: widths 4 and 8, plus Q4_K widths
// 5 and 9 (anchor plus four or eight proposals); the donor's shape
// predicates, written for Qwen3.8-27B's dimensions, restated for this model's
// classes (a long contraction k >= 2m takes the donor's FFN-down shape, an
// output of 65536 rows or more its vocabulary-head shape); Q8_0 takes this
// repository's sixteen-row shape at the narrower width (the donor runs Q8_0
// through another kernel); the shape table is plain C++ so the CPU mirror
// muse_glimmer.gguf_kquant_cpu walks the same shapes; namespace
// muse_glimmer::gufo_kernels. Kernel arithmetic: unchanged
// (small_batch_gemm.hpp).
#ifndef MUSE_GLIMMER_GUFO_KERNELS_SMALL_BATCH_ROWS_WAVE64_HPP_
#define MUSE_GLIMMER_GUFO_KERNELS_SMALL_BATCH_ROWS_WAVE64_HPP_

#include <cstddef>
#include <cstdint>

#include "quant_blocks.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace muse_glimmer::gufo_kernels {

// One block shape of SmallBatchKQuantExactFp32GEMMKernel (template arguments
// WavesPerBlock, RowsPerWave, TilesPerStage, MinWaves, TokensPerStep,
// LogicalLanes; the hardware wave is 64 lanes, NarrowIndex is true, one token
// group, no SwiGLU, no masking). The output schedule is the donor's default
// for the width (kKQuantDistributedOutput).
struct RowsShape {
  std::uint32_t waves;
  std::size_t rows_per_wave;
  std::size_t tiles;
  std::uint32_t min_waves;
  std::size_t tokens_per_step;
  std::uint32_t lanes;

  constexpr std::size_t RowsPerBlock() const {
    return waves * rows_per_wave * (32 / lanes);
  }
};

enum class RowsShapeId : std::uint8_t {
  kQ4Width4,      // donor Q4_K batch 4: <16, 4, 2, 4> (step = width)
  kQ4Width4Down,  // donor Q4_K batch 4, FFN down: <8, 4, 2, 4, 1>
  kQ4Width5,      // donor Q4_K batch 5
  kQ4Width5Down,  // donor Q4_K batch 5, FFN down
  kQ4Width9,      // donor Q4_K batch 9
  kQ4Width8,      // donor Q4_K batch 8: <16, 4, 2, 4> (step = width)
  kQ5Width4,      // donor Q5_K batch 4: <16, 4, 1, 4, 2>
  kQ5Width8,      // donor Q5_K batch 8: <8, 4, 1, 4, 1>
  kQ5Width8Down,  // donor Q5_K batch 8, FFN down: <16, 4, 1, 4, 1>
  kQ6Width4,      // verify_gemm_27b Linux Q6_K batch 4: <8, 4, 1, 4, 1>
  kQ6Width8,      // donor Q6_K batch 8: <16, 3, 2, 1> (step = width)
  kQ6Width8Head,  // donor Q6_K batch 8, vocabulary head: <8, 6, 1, 4, 1>
  kQ8Width4,      // this repository's sixteen-row shape: <8, 6, 1, 4, 1>
  kQ8Width8,      // the same at width 8
};

inline constexpr RowsShape kRowsShapes[] = {
    {16, 4, 2, 4, 4, 32},   // kQ4Width4
    {8, 4, 2, 4, 1, 32},    // kQ4Width4Down
    {16, 3, 2, 12, 5, 32},  // kQ4Width5
    {16, 4, 1, 4, 5, 32},   // kQ4Width5Down
    {8, 4, 1, 4, 1, 32},    // kQ4Width9
    {16, 4, 2, 4, 8, 32},   // kQ4Width8
    {16, 4, 1, 4, 2, 32},   // kQ5Width4
    {8, 4, 1, 4, 1, 32},    // kQ5Width8
    {16, 4, 1, 4, 1, 32},   // kQ5Width8Down
    {8, 4, 1, 4, 1, 32},    // kQ6Width4
    {16, 3, 2, 1, 8, 32},   // kQ6Width8
    {8, 6, 1, 4, 1, 32},    // kQ6Width8Head
    {8, 6, 1, 4, 1, 32},    // kQ8Width4
    {8, 6, 1, 4, 1, 32},    // kQ8Width8
};

constexpr const RowsShape& Shape(RowsShapeId id) {
  return kRowsShapes[static_cast<std::size_t>(id)];
}

// The shape a launch of `width` rows of a `type` matrix w [m][k]
// takes. Only the speed depends on the choice.
constexpr RowsShapeId SelectRowsShape(GgmlType type, std::size_t width,
                                      std::size_t m, std::size_t k) {
  const bool down = k >= 2 * m;  // FFN down, the drafter's fc
  const bool head = m >= 65536;  // the vocabulary head
  const bool four = width == 4;
  switch (type) {
    case GgmlType::kQ4_K:
      if (width == 5)
        return down ? RowsShapeId::kQ4Width5Down : RowsShapeId::kQ4Width5;
      if (width == 9)
        return RowsShapeId::kQ4Width9;
      return four ? (down ? RowsShapeId::kQ4Width4Down : RowsShapeId::kQ4Width4)
                  : RowsShapeId::kQ4Width8;
    case GgmlType::kQ5_K:
      return four
                 ? RowsShapeId::kQ5Width4
                 : (down ? RowsShapeId::kQ5Width8Down : RowsShapeId::kQ5Width8);
    case GgmlType::kQ6_K:
      return four
                 ? RowsShapeId::kQ6Width4
                 : (head ? RowsShapeId::kQ6Width8Head : RowsShapeId::kQ6Width8);
    default:
      return four ? RowsShapeId::kQ8Width4 : RowsShapeId::kQ8Width8;
  }
}

// The donor's output schedule for a wave64 launch of this width
// (small_batch_gemm.hpp kKQuantDistributedOutput): eight-token Q4_K and Q5_K
// groups spread their stores over the lanes.
constexpr bool RowsDistributedOutput(GgmlType type, std::size_t width) {
  return width == 8 && (type == GgmlType::kQ4_K || type == GgmlType::kQ5_K);
}

#if defined(__HIPCC__)
// y [width][m] = x [width][k] x w^T for a block-quantized w [m][k] stored as
// in the GGUF, width 4, 8 or (Q4_K only) 5, 9, compiled with the donor's option
// for these shapes (-mwavefrontsize64). x must hold `width` rows (padding rows
// are computed and written like real ones). Every row is computed on its own:
// its bits are those of the same row in a sixteen-row launch
// (LaunchKQuantSixteenWave64; checked on the device by
// muse_glimmer.gpu.q4_kernels, "narrow bits same"). The caller validates the
// shape as for the sixteen-row launch.
void LaunchKQuantRowsWave64(GgmlType type, const void* w, const float* x,
                            float* y, std::size_t m, std::size_t k,
                            hipStream_t stream, std::size_t width);

// Verified 1.5 uniform Q4_K, k divisible by 512. The 4- and 5-row
// specializations apply only to compact layers.
void LaunchUniformRowsWave64(const void* w, const float* x, float* y,
                             std::size_t m, std::size_t k, hipStream_t stream,
                             std::size_t width, bool compact);

// Local SwiGLU over two compact 1.5 layer matrices.
void LaunchSwiGLURows(const void* gate, const void* up, const float* x,
                      float* y, unsigned width, hipStream_t stream);
#endif

}  // namespace muse_glimmer::gufo_kernels

#endif  // MUSE_GLIMMER_GUFO_KERNELS_SMALL_BATCH_ROWS_WAVE64_HPP_
