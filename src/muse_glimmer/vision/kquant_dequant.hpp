// SPDX-License-Identifier: MIT
// CPU dequantization of Q4_K and Q6_K blocks for the mmproj loader: forwarders
// to the one vendored copy (Gufo v0.41.0 @ 06aea4c, MIT,
// third_party/gufo-qwen-kernels/ggml_dequant.*; see THIRD_PARTY_NOTICES.md),
// plus the BF16 rounding the tower's upload buffers need. HIP-free.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "third_party/gufo-qwen-kernels/ggml_dequant.hpp"

namespace muse_glimmer::vision::kquant {

inline constexpr std::size_t kBlockElements = 256;
inline constexpr std::size_t kQ4KBlockBytes = 144;
inline constexpr std::size_t kQ6KBlockBytes = 210;

inline float Fp16ToFloat(std::uint16_t half) noexcept {
  return gufo_quant::Fp16ToFloat(half);
}

// `src` holds count / 256 blocks (may be unaligned); `dst` receives count
// floats.
inline void DequantizeQ4K(const void* src, float* dst, std::size_t count) {
  gufo_quant::DequantizeQ4_K(src, dst, count);
}
inline void DequantizeQ6K(const void* src, float* dst, std::size_t count) {
  gufo_quant::DequantizeQ6_K(src, dst, count);
}

// Round to nearest even, NaN kept quiet.
inline std::uint16_t FloatToBf16(float value) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
  const std::uint32_t rounding = 0x7FFFU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>((bits + rounding) >> 16);
}

}  // namespace muse_glimmer::vision::kquant
