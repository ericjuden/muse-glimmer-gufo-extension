// CPU dequantization of the GGML K-quant formats the Muse-Glimmer vision
// projector uses (Q4_K and Q6_K), plus the BF16 rounding the tower's upload
// buffers need.
//
// Adapted and modified from Gufo v0.41.0 (06aea4c, MIT, Copyright (c) 2026
// gufo contributors; licence text in third_party/gufo-LICENSE-MIT):
// src/runtime/quant/ggml_dequant.cpp (Fp16ToFloat, GetQ4ScaleMin, Q4Value,
// Q6Value, DequantizeQ4_K, DequantizeQ6_K) and the block layouts of
// src/runtime/quant/ggml_dequant.hpp. Changes: own namespace, only the two
// formats used here, row-at-a-time interface, no dependency on Gufo's
// internal headers. This is a private copy until the release's
// third_party/gufo-qwen-kernels copy (package Q2) lands; the integration
// replaces it with that one (docs/STATUS.md).
#pragma once

#include <cstddef>
#include <cstdint>

namespace muse_glimmer::vision::kquant {

inline constexpr std::size_t kBlockElements = 256;
inline constexpr std::size_t kQ4KBlockBytes = 144;
inline constexpr std::size_t kQ6KBlockBytes = 210;

float Fp16ToFloat(std::uint16_t half) noexcept;

// `count` must be a multiple of kBlockElements; `src` holds count/256 blocks.
void DequantizeQ4K(const void* src, float* dst, std::size_t count) noexcept;
void DequantizeQ6K(const void* src, float* dst, std::size_t count) noexcept;

// float -> bfloat16, round to nearest even; NaN stays a quiet NaN.
std::uint16_t FloatToBf16(float value) noexcept;

}  // namespace muse_glimmer::vision::kquant
