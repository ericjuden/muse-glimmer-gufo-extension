// SPDX-License-Identifier: MIT
// TEST-ONLY. CPU dequantization of the K-quant and Q8_0 blocks of the GGUF
// format, one function per type, returning FP32 exactly as gguf-py's
// gguf.quants.dequantize does (same operation order, so the results are equal
// bit for bit; tests/gguf_reference_tiny_test.cpp checks it).
//
// Private copy of DequantizeQ4_K, DequantizeQ5_K, DequantizeQ6_K and
// DequantizeQ8_0 from Gufo v0.41.0 src/runtime/quant/ggml_dequant.cpp (MIT,
// Gufo authors), block layouts as in ggml-common.h. Changes: standalone
// (no Gufo headers), one rounding per operation (no fused multiply-add),
// scalar loops only. Replace by the vendored third_party copy when the engine
// package's one lands. Never linked into a provider.
#pragma once

#include <cstddef>
#include <cstdint>

namespace muse_glimmer {

// `src` points at k / 256 blocks (k / 32 for Q8_0); `dst` receives k floats.
void DequantizeQ4K(const void* src, float* dst, std::size_t k);
void DequantizeQ5K(const void* src, float* dst, std::size_t k);
void DequantizeQ6K(const void* src, float* dst, std::size_t k);
void DequantizeQ8_0(const void* src, float* dst, std::size_t k);

float HalfToFloat(std::uint16_t bits);

inline constexpr std::size_t kBlockQ4K = 144, kBlockQ5K = 176,
                             kBlockQ6K = 210, kBlockQ8_0 = 34;

}  // namespace muse_glimmer
