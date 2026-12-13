// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/families/qwen/hip_common/quant_ops.hpp (lines 702-849:
//   kRuntimeSub16Type, QuantWarpSub16Dot, QuantWarpBlockDot).
// Changes for the Muse-Glimmer extension: the block layouts and the decode
// moved to quant_blocks.hpp (same code); QuantWarpBlockDot cut to Q8_0, Q4_K,
// Q5_K and Q6_K (the Q8_K branch and the runtime-type IQ route removed);
// namespace muse_glimmer::gufo_kernels; the ENGINE_ENABLE_HIP guard removed.
// One arithmetic change (muse_glimmer 0.4.0): the Q8_0 branch of
// QuantWarpBlockDot takes the sixteen-row kernel's sub-block order
// (QuantWarpSub16SymmetricDot, new) instead of the per-block warp reduction,
// because the device showed other bits for Q8_0 between the GEMV and the
// sixteen-row kernel. The K-quant arithmetic and order are unchanged. Device
// code only.
#ifndef MUSE_GLIMMER_GUFO_KERNELS_QUANT_OPS_HPP_
#define MUSE_GLIMMER_GUFO_KERNELS_QUANT_OPS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "quant_blocks.hpp"

namespace muse_glimmer::gufo_kernels {

/// Template argument of QuantWarpSub16Dot meaning "decode the runtime type".
inline constexpr core::GgmlType kRuntimeSub16Type = core::GgmlType::kF32;

/// The sub16 route of QuantWarpBlockDot: each lane owns the sub-blocks
/// lane_id, lane_id + 32, ... of [s0, s1), then the warp reduces. Type fixes
/// the format at compile time, or is kRuntimeSub16Type to decode `type`.
template<core::GgmlType Type, typename TX>
__device__ inline float QuantWarpSub16Dot(core::GgmlType type,
                                          const char* __restrict__ row,
                                          const TX* __restrict__ x,
                                          std::size_t s0, std::size_t s1,
                                          std::size_t lane_id) {
  const core::GgmlType decode_type = (Type == kRuntimeSub16Type) ? type : Type;
  float sumf = 0.0F;
  QuantSub16 sub;
  for (std::size_t sb = s0 + lane_id; sb < s1; sb += 32) {
    DecodeQuantSub16(decode_type, row, sb, sub);
    const TX* xb = x + (sb * 16);
    float dot = 0.0F;
    float xsum = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float xv = static_cast<float>(xb[j]);
      dot += static_cast<float>(sub.q[j]) * xv;
      xsum += xv;
    }
    sumf += (sub.scale * dot) - (sub.offset * xsum);
  }
  for (int off = 16; off > 0; off >>= 1) {
    sumf += __shfl_xor(sumf, off);
  }
  return sumf;
}

/// Muse-Glimmer: the sub16 route for a symmetric format (no offset term), in
/// the order of SmallBatchKQuantExactFp32GEMMKernel's symmetric branch: lane l
/// owns the sub-blocks l, l + 32, ...; per sub-block a sequential 16-term dot,
/// then the scaled dot rounded on its own (contraction off) and accumulated;
/// then the descending butterfly. Used for Q8_0, so that a one-row Q8_0
/// product gives the bits of the sixteen-row kernel.
template<core::GgmlType Type, typename TX>
__device__ inline float QuantWarpSub16SymmetricDot(
    const char* __restrict__ row, const TX* __restrict__ x, std::size_t s0,
    std::size_t s1, std::size_t lane_id) {
  float sumf = 0.0F;
  QuantSub16 sub;
  for (std::size_t sb = s0 + lane_id; sb < s1; sb += 32) {
    DecodeQuantSub16(Type, row, sb, sub);
    const TX* xb = x + (sb * 16);
    float dot = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      dot += static_cast<float>(sub.q[j]) * static_cast<float>(xb[j]);
    }
    {
#pragma clang fp contract(off)
      const float contribution = sub.scale * dot;
      sumf += contribution;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    sumf += __shfl_xor(sumf, off);
  }
  return sumf;
}

// Warp-parallel quant row-dot, templated on the input element type TX. ONE
// warp cooperates: all 32 lanes process a slice of the row's quant blocks
// (b in [b0,b1)), then reduce via __shfl_xor. Returns this warp's partial
// row-dot ONLY IN LANE 0 (other lanes return 0). With num_warps == 1 the warp
// processes the entire row.
template<typename TX>
__device__ __forceinline__ float QuantWarpBlockDot(
    core::GgmlType type, const void* __restrict__ base, std::size_t row_idx,
    const TX* __restrict__ x, std::size_t K, std::size_t lane_id,
    std::size_t warp_id, std::size_t num_warps) {
  const std::size_t qk = QuantBlockQK(type);
  const std::size_t block_bytes = QuantBlockBytes(type);
  const char* row =
      static_cast<const char*>(base) + (row_idx * (K / qk * block_bytes));
  const std::size_t num_blocks = K / qk;
  const std::size_t chunk = (num_blocks + num_warps - 1) / num_warps;
  const std::size_t b0 = warp_id * chunk;
  const std::size_t b1 = (b0 + chunk < num_blocks) ? (b0 + chunk) : num_blocks;
  float sumf = 0.0F;
  switch (type) {
    case core::GgmlType::kQ8_0: {
      // Muse-Glimmer: the donor reduces each 32-value block across the warp
      // (lane = element), which is another order than the sixteen-row kernel
      // (lane = 16-value sub-block). One-row Q8_0 products must give that
      // kernel's bits (drafted rounds verify with it, decoding uses this
      // GEMV), so Q8_0 takes the sub16 order here (gpu.q4_kernels, "GEMV bits").
      sumf = QuantWarpSub16SymmetricDot<core::GgmlType::kQ8_0>(
          row, x, b0 * (qk / 16), b1 * (qk / 16), lane_id);
      break;
    }
    default: {
      // Each lane owns whole 16-element sub-blocks; the K-quants get a copy of
      // the loop specialized on the format, with the same arithmetic.
      const std::size_t s0 = b0 * (qk / 16);
      const std::size_t s1 = b1 * (qk / 16);
      switch (type) {
        case core::GgmlType::kQ4_K:
          sumf = QuantWarpSub16Dot<core::GgmlType::kQ4_K>(type, row, x, s0, s1,
                                                          lane_id);
          break;
        case core::GgmlType::kQ5_K:
          sumf = QuantWarpSub16Dot<core::GgmlType::kQ5_K>(type, row, x, s0, s1,
                                                          lane_id);
          break;
        case core::GgmlType::kQ6_K:
          sumf = QuantWarpSub16Dot<core::GgmlType::kQ6_K>(type, row, x, s0, s1,
                                                          lane_id);
          break;
        default:
          break;
      }
      break;
    }
  }
  if (lane_id != 0)
    return 0.0F;
  return sumf;
}

}  // namespace muse_glimmer::gufo_kernels

#endif  // MUSE_GLIMMER_GUFO_KERNELS_QUANT_OPS_HPP_
