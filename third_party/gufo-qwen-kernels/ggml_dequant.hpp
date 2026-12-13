// TEST-ONLY CPU oracle: exact dequantization of the block formats.
// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/runtime/quant/ggml_dequant.hpp.
// Changes for the Muse-Glimmer extension: cut to Q4_K, Q5_K, Q6_K and Q8_0
// dequantization and the half conversion; namespace
// muse_glimmer::gufo_quant; no Gufo include. Never linked into a provider.
#ifndef MUSE_GLIMMER_GUFO_QUANT_GGML_DEQUANT_HPP_
#define MUSE_GLIMMER_GUFO_QUANT_GGML_DEQUANT_HPP_

#include <cstddef>
#include <cstdint>

namespace muse_glimmer::gufo_quant {

#pragma pack(push, 1)
struct block_q4_K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
struct block_q5_K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};
struct block_q6_K {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  std::uint16_t d;
};
// Q8_0: fp16 scale + 32 int8 quantized values (QK=32).
struct block_q8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};
#pragma pack(pop)

static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

// Standard 16-bit float helper
float Fp16ToFloat(std::uint16_t h) noexcept;

// Dequantize one row of k values (k a multiple of the block size).
void DequantizeQ4_K(const void* src, float* dst, std::size_t k);
void DequantizeQ5_K(const void* src, float* dst, std::size_t k);
void DequantizeQ6_K(const void* src, float* dst, std::size_t k);
void DequantizeQ8_0(const void* src, float* dst, std::size_t k);

}  // namespace muse_glimmer::gufo_quant

#endif  // MUSE_GLIMMER_GUFO_QUANT_GGML_DEQUANT_HPP_
