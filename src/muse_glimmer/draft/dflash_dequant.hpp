// TEST-ONLY CPU dequantization of Q4_K and Q6_K rows for the DFlash reference
// drafter (dflash_reference.hpp); never a source of a provider target.
// Own work (MIT), with the block layouts and the element formulas of Gufo
// v0.41.0 src/runtime/quant/ggml_dequant.{hpp,cpp} (06aea4c, MIT, "gufo
// contributors"), which follow ggml-quants.c (llama.cpp, MIT). Changes: only
// the two types this package reads, in a private namespace so that the
// dequantizers of the other packages of this release never collide with it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace muse_glimmer::draft_testing {

// Q4_K: 144-byte blocks of 256 elements (d, dmin, 12 packed 6-bit scale/min
// pairs, 128 bytes of nibbles). Q6_K: 210-byte blocks (128 low nibble bytes,
// 64 high 2-bit bytes, 16 int8 scales, d).
inline constexpr std::size_t kQ4KBlockBytes = 144;
inline constexpr std::size_t kQ6KBlockBytes = 210;
inline constexpr std::size_t kKQuantBlockElements = 256;

float HalfToFloat(std::uint16_t half);
void DequantizeQ4K(const void* blocks, float* out, std::size_t elements);
void DequantizeQ6K(const void* blocks, float* out, std::size_t elements);

}  // namespace muse_glimmer::draft_testing
