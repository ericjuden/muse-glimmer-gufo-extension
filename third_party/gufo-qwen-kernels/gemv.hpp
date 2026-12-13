// Declarations of the vendored single-row kernels (gemv_quant.hip, gemv.hip).
// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE): the declarations of
// LaunchQ8KBlockGEMV and LaunchGEMV in src/families/qwen/kernels/ops/gemm.hpp.
// Changes: the GEMM route and mode arguments removed (one route per type
// here), the local GgmlType mirror, namespace muse_glimmer::gufo_kernels.
#ifndef MUSE_GLIMMER_GUFO_KERNELS_GEMV_HPP_
#define MUSE_GLIMMER_GUFO_KERNELS_GEMV_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>

#include "quant_blocks.hpp"

namespace muse_glimmer::gufo_kernels {

// y[M] = A[M][K] x[K] for a block-quantized A (Q8_0, Q4_K, Q5_K, Q6_K),
// one warp per row, every format in the sixteen-row batch kernel's order
// (Q8_0 through the sixteen-element route since 0.3.1; see gemv_quant.hip).
void LaunchQ8KBlockGEMV(const void* A, core::GgmlType type, const float* x,
                        float* y, std::size_t M, std::size_t K,
                        hipStream_t stream);

// y[M] = A[M][K] x[K]: F32 A through the dense block GEMV, the block formats
// through LaunchQ8KBlockGEMV.
void LaunchGEMV(const void* A, core::GgmlType a_type, const float* x, float* y,
                std::size_t M, std::size_t K, hipStream_t stream);

}  // namespace muse_glimmer::gufo_kernels

#endif  // MUSE_GLIMMER_GUFO_KERNELS_GEMV_HPP_
