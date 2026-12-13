// SPDX-License-Identifier: MIT
// TEST-ONLY. Names the reference code uses for the CPU dequantization of the
// GGUF K-quant and Q8_0 blocks. There is one implementation in the tree: the
// vendored Gufo v0.41.0 copy (third_party/gufo-qwen-kernels/ggml_dequant.*,
// MIT), which tests/gguf_reference_tiny_test.cpp checks against gguf-py bit
// for bit (compile it with -ffp-contract=off). Never linked into a provider.
#pragma once

#include <cstddef>
#include <cstdint>

#include "third_party/gufo-qwen-kernels/ggml_dequant.hpp"

namespace muse_glimmer {

// `src` points at k / 256 blocks (k / 32 for Q8_0); `dst` receives k floats.
inline void DequantizeQ4K(const void* src, float* dst, std::size_t k) {
  gufo_quant::DequantizeQ4_K(src, dst, k);
}
inline void DequantizeQ5K(const void* src, float* dst, std::size_t k) {
  gufo_quant::DequantizeQ5_K(src, dst, k);
}
inline void DequantizeQ6K(const void* src, float* dst, std::size_t k) {
  gufo_quant::DequantizeQ6_K(src, dst, k);
}
inline void DequantizeQ8_0(const void* src, float* dst, std::size_t k) {
  gufo_quant::DequantizeQ8_0(src, dst, k);
}

inline float HalfToFloat(std::uint16_t bits) {
  return gufo_quant::Fp16ToFloat(bits);
}

inline constexpr std::size_t kBlockQ4K = 144, kBlockQ5K = 176, kBlockQ6K = 210,
                             kBlockQ8_0 = 34;

}  // namespace muse_glimmer
