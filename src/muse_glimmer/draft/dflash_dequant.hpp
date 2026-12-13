// SPDX-License-Identifier: MIT
// TEST-ONLY. Names the drafter's CPU reference uses for Q4_K and Q6_K
// dequantization: forwarders to the one vendored copy (Gufo v0.41.0,
// third_party/gufo-qwen-kernels/ggml_dequant.*, MIT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "third_party/gufo-qwen-kernels/ggml_dequant.hpp"

namespace muse_glimmer::draft_testing {

inline constexpr std::size_t kQ4KBlockBytes = 144;
inline constexpr std::size_t kQ6KBlockBytes = 210;
inline constexpr std::size_t kKQuantBlockElements = 256;

inline float HalfToFloat(std::uint16_t half) {
  return gufo_quant::Fp16ToFloat(half);
}
inline void DequantizeQ4K(const void* blocks, float* out,
                          std::size_t elements) {
  gufo_quant::DequantizeQ4_K(blocks, out, elements);
}
inline void DequantizeQ6K(const void* blocks, float* out,
                          std::size_t elements) {
  gufo_quant::DequantizeQ6_K(blocks, out, elements);
}

}  // namespace muse_glimmer::draft_testing
