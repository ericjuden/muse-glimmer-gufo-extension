// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/families/qwen/kernels/gemv_quant.hip.
// Changes for the Muse-Glimmer extension: cut to Q8_0, Q4_K, Q5_K and Q6_K
// (the Q8_K branch of the two-row kernel and the IQ4_XS specialization
// removed); the local GgmlType mirror; namespace
// muse_glimmer::gufo_kernels; includes; the ENGINE_ENABLE_HIP guard removed.
// Arithmetic unchanged for Q4_K, Q5_K and Q6_K. Q8_0 (Muse-Glimmer change,
// 0.3.1): LaunchQ8KBlockGEMV sends it to Q8_0Sub16GEMVKernel, the K-quants'
// sixteen-element route (QuantWarpSub16Dot), so a decoded row has the bits of
// the sixteen-row and grouped launches. The donor's Q8_0 routes (the two-row
// kernel's Q8_0 branch and QuantWarpBlockDot's Q8_0 case) reduce each
// 32-value block across the warp first, a different order: on the device
// they differed in the last bits from the batch kernel on every Q8_0 class
// of the UD-Q5_K_XL and UD-Q6_K_XL files (gpu.q4_kernels). They stay in the
// file, unused for Q8_0. Compiled with the donor's options for this file
// (none beyond the target's; wave32).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "gemv.hpp"
#include "quant_ops.hpp"

namespace muse_glimmer::gufo_kernels {

template<std::uint32_t WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q8KBlockGEMVKernel(const void* __restrict__ A, core::GgmlType type,
                            const float* __restrict__ x, float* __restrict__ y,
                            std::size_t M, std::size_t K) {
  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t m = (blockIdx.x * WavesPerBlock) + warp_id;
  if (m >= M) {
    return;
  }

  const float sumf = QuantWarpBlockDot(type, A, m, x, K, lane_id, 0, 1);
  if (lane_id == 0) {
    y[m] = sumf;
  }
}

template<std::uint32_t WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q8KBlockGEMVKernel_2Rows(const void* __restrict__ A,
                                  core::GgmlType type,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, std::size_t M,
                                  std::size_t K) {
  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t pair_idx = (blockIdx.x * WavesPerBlock) + warp_id;
  const std::size_t m0 = pair_idx * 2;
  const std::size_t m1 = m0 + 1;
  if (m0 >= M) {
    return;
  }

  if (type == core::GgmlType::kQ8_0) {
    const std::size_t num_blocks = K / kQ8_0BlockSize;
    const auto* row0_blocks =
        static_cast<const Q8_0Block*>(A) + (m0 * num_blocks);
    const auto* row1_blocks =
        (m1 < M) ? (static_cast<const Q8_0Block*>(A) + (m1 * num_blocks))
                 : nullptr;
    float sum0 = 0.0F;
    float sum1 = 0.0F;

    for (std::size_t b = lane_id; b < num_blocks; b += 32) {
      const float* xb = x + (b * kQ8_0BlockSize);
      const Q8_0Block& wblk0 = row0_blocks[b];
      const float d0 = KqHalfToFloat(wblk0.d);
      float blk_dot0 = 0.0F;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        blk_dot0 += static_cast<float>(wblk0.qs[i]) * xb[i];
      }
      sum0 += d0 * blk_dot0;

      if (row1_blocks != nullptr) {
        const Q8_0Block& wblk1 = row1_blocks[b];
        const float d1 = KqHalfToFloat(wblk1.d);
        float blk_dot1 = 0.0F;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          blk_dot1 += static_cast<float>(wblk1.qs[i]) * xb[i];
        }
        sum1 += d1 * blk_dot1;
      }
    }

    for (int off = 16; off > 0; off >>= 1) {
      sum0 += __shfl_xor(sum0, off);
      sum1 += __shfl_xor(sum1, off);
    }

    if (lane_id == 0) {
      y[m0] = sum0;
      if (m1 < M) {
        y[m1] = sum1;
      }
    }
    return;
  }

  const float s0 = QuantWarpBlockDot(type, A, m0, x, K, lane_id, 0, 1);
  const float s1 =
      (m1 < M) ? QuantWarpBlockDot(type, A, m1, x, K, lane_id, 0, 1) : 0.0F;
  if (lane_id == 0) {
    y[m0] = s0;
    if (m1 < M) {
      y[m1] = s1;
    }
  }
}

// Q8_0 in the order of SmallBatchKQuantExactFp32GEMMKernel (Muse-Glimmer
// change): one warp per row; lane l owns the sixteen-element halves l, l + 32,
// ... of the row's blocks (sequential sixteen-term dot, then scale times dot
// added to the lane's sum), then the descending butterfly. This is the
// K-quants' route below with the Q8_0 decode, so the arithmetic of every
// format is the batch kernel's.
template<std::uint32_t WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q8_0Sub16GEMVKernel(const void* __restrict__ A,
                             const float* __restrict__ x,
                             float* __restrict__ y, std::size_t M,
                             std::size_t K) {
  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t m = (blockIdx.x * WavesPerBlock) + warp_id;
  if (m >= M) {
    return;
  }
  const char* row = static_cast<const char*>(A) +
                    (m * ((K / kQ8_0BlockSize) * sizeof(Q8_0Block)));
  const float sumf = QuantWarpSub16Dot<core::GgmlType::kQ8_0>(
      core::GgmlType::kQ8_0, row, x, 0, K / 16, lane_id);
  if (lane_id == 0) {
    y[m] = sumf;
  }
}

// Launches the block GEMV.
void LaunchQ8KBlockGEMV(const void* A, core::GgmlType type, const float* x,
                        float* y, std::size_t M, std::size_t K,
                        hipStream_t stream) {
  constexpr std::uint32_t kWavesPerBlock = 4;
  constexpr std::uint32_t kBlockThreads = kWavesPerBlock * 32;

  if (type == core::GgmlType::kQ8_0) {
    const std::size_t grid = (M + kWavesPerBlock - 1U) / kWavesPerBlock;
    Q8_0Sub16GEMVKernel<kWavesPerBlock>
        <<<grid, kBlockThreads, 0, stream>>>(A, x, y, M, K);
    return;
  }

  // The K-quants take one row per warp: the two-row kernel runs its rows one
  // after the other, so it only halves the warps in flight.
  const bool one_row_per_warp = type == core::GgmlType::kQ4_K ||
                                type == core::GgmlType::kQ5_K ||
                                type == core::GgmlType::kQ6_K;
  if (!one_row_per_warp && M >= 2 && (M % 2 == 0)) {
    const std::size_t num_pairs = M / 2;
    const std::size_t grid = (num_pairs + kWavesPerBlock - 1U) / kWavesPerBlock;
    Q8KBlockGEMVKernel_2Rows<kWavesPerBlock>
        <<<grid, kBlockThreads, 0, stream>>>(A, type, x, y, M, K);
    return;
  }

  const std::size_t grid = (M + kWavesPerBlock - 1U) / kWavesPerBlock;
  Q8KBlockGEMVKernel<kWavesPerBlock>
      <<<grid, kBlockThreads, 0, stream>>>(A, type, x, y, M, K);
}

}  // namespace muse_glimmer::gufo_kernels
