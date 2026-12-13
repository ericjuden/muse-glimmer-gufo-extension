// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/families/qwen/kernels/gemv.hip (FastGEMVBlockKernel, LaunchGEMV).
// Changes for the Muse-Glimmer extension: the F32 path of
// FastGEMVBlockKernel only (its type argument, the BF16 path and
// Wave32GEMVKernel_1Row removed: no BF16 matrix here); LaunchGEMV without the Qwen GEMM route table and the
// dispatch telemetry: F32 goes to the 256-thread dense GEMV (the donor's
// baseline route), the block formats to LaunchQ8KBlockGEMV (the donor's
// quant-direct route); the local GgmlType mirror; namespace
// muse_glimmer::gufo_kernels; the ENGINE_ENABLE_HIP guard removed.
// Arithmetic unchanged.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "gemv.hpp"

namespace muse_glimmer::gufo_kernels {

__global__ void FastGEMVBlockKernel(const void* __restrict__ A,
                                    const float* __restrict__ x,
                                    float* __restrict__ y, std::size_t M,
                                    std::size_t K) {
  const std::size_t m = blockIdx.x;
  if (m >= M)
    return;

  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t block_threads = blockDim.x;

  float dot = 0.0F;
  const auto* row = static_cast<const float*>(A) + (m * K);
  const std::size_t K_vec = K / 4;
  const auto* row_vec = reinterpret_cast<const float4*>(row);

  for (std::size_t vi = tid; vi < K_vec; vi += block_threads) {
    const float4 v = row_vec[vi];
    const std::size_t k = vi * 4;
    const float4 xv = *reinterpret_cast<const float4*>(&x[k]);
    dot += (v.x * xv.x) + (v.y * xv.y) + (v.z * xv.z) + (v.w * xv.w);
  }
  for (std::size_t k = (K_vec * 4) + tid; k < K; k += block_threads) {
    dot += row[k] * x[k];
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    dot += __shfl_xor(dot, offset);
  }

  __shared__ float s_warp_sums[16];
  if (lane_id == 0) {
    s_warp_sums[warp_id] = dot;
  }
  __syncthreads();

  if (warp_id == 0) {
    const std::size_t num_warps = block_threads >> 5u;
    float block_sum = (lane_id < num_warps) ? s_warp_sums[lane_id] : 0.0F;
    for (int offset = static_cast<int>(num_warps / 2); offset > 0;
         offset >>= 1) {
      block_sum += __shfl_xor(block_sum, offset);
    }
    if (lane_id == 0) {
      const float r = 0.0F;
      y[m] = block_sum + r;
    }
  }
}

void LaunchGEMV(const void* A, core::GgmlType a_type, const float* x, float* y,
                std::size_t M, std::size_t K, hipStream_t stream) {
  switch (a_type) {
    case core::GgmlType::kF32:
      FastGEMVBlockKernel<<<M, 256, 0, stream>>>(A, x, y, M, K);
      return;
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
      LaunchQ8KBlockGEMV(A, a_type, x, y, M, K, stream);
      return;
  }
  std::abort();
}

}  // namespace muse_glimmer::gufo_kernels
