// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/families/qwen/kernels/small_batch_quant16_wave64.hpp.
// Changes for the Muse-Glimmer extension: the type is the local GgmlType
// mirror (quant_blocks.hpp); Q6_K and Q8_0 accepted besides Q4_K and Q5_K;
// one or four groups per launch; the ragged single-group variant
// (valid_rows) removed. Local SwiGLU uses two compact weight buffers.
// Namespace muse_glimmer::gufo_kernels; the
// ENGINE_ENABLE_HIP guard removed.
#ifndef MUSE_GLIMMER_GUFO_KERNELS_SMALL_BATCH_QUANT16_WAVE64_HPP_
#define MUSE_GLIMMER_GUFO_KERNELS_SMALL_BATCH_QUANT16_WAVE64_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>

#include "quant_blocks.hpp"

namespace muse_glimmer::gufo_kernels {

// Groups of sixteen activation rows (x [groups * 16][k] FP32, row-major)
// times a block-quantized matrix w [m][k] stored as in the GGUF, into
// y [groups * 16][m] FP32, compiled with the donor's qualified scheduler
// (wave64, iterative ILP). One or four groups per launch. Each row of x is
// computed on its own: its result does not depend on the other rows or on
// the group count. The caller validates the shape (k a whole number of
// blocks, m * row bytes within 32-bit indexing).
void LaunchKQuantSixteenWave64(core::GgmlType type, const void* w,
                               const float* x, float* y, std::size_t m,
                               std::size_t k, hipStream_t stream,
                               std::size_t groups);

// One or four groups of sixteen FP32 rows on validated Muse-Glimmer 1.5 blocks.
// Compact layer matrices use 512-column tiles and the original row stride.
void LaunchUniformQ4Wave64(const void* w, const float* x, float* y,
                           std::size_t m, std::size_t k, hipStream_t stream,
                           std::size_t groups, bool compact = false);

void LaunchSwiGLUFull(const void* gate, const void* up, const float* x,
                      float* y, bool four_groups, hipStream_t stream);

}  // namespace muse_glimmer::gufo_kernels

#endif  // MUSE_GLIMMER_GUFO_KERNELS_SMALL_BATCH_QUANT16_WAVE64_HPP_
