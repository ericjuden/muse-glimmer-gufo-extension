// SPDX-License-Identifier: MIT
// TEST-ONLY. See reference_dequant.hpp for the donor credit (Gufo v0.41.0
// src/runtime/quant/ggml_dequant.cpp, MIT).
#include "reference_dequant.hpp"

#include <cmath>
#include <cstring>

namespace muse_glimmer {

float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t mant = h & 0x3FFU;
  std::uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {  // subnormal: mant * 2^-24, exact in FP32
      const float f = std::ldexp(static_cast<float>(mant), -24);
      std::memcpy(&bits, &f, 4);
      bits |= sign;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

namespace {

// Each product is rounded to float before it is used again, as numpy does it
// (volatile: no contraction into a fused multiply-add, whatever the flags).
inline float Mul(float a, float b) {
  volatile float p = a * b;
  return p;
}

// ggml get_scale_min_k4: scale and minimum of sub-block j (0..7).
void ScaleMin(std::size_t j, const std::uint8_t* q, std::uint8_t& sc,
              std::uint8_t& mn) {
  if (j < 4) {
    sc = q[j] & 63U;
    mn = q[j + 4] & 63U;
  } else {
    sc = static_cast<std::uint8_t>((q[j + 4] & 0x0FU) |
                                   ((q[j - 4] >> 6U) << 4U));
    mn = static_cast<std::uint8_t>((q[j + 4] >> 4U) | ((q[j] >> 6U) << 4U));
  }
}

std::uint16_t U16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0] | (p[1] << 8U));
}

}  // namespace

// block_q4_K: d (f16), dmin (f16), scales[12], qs[128].
void DequantizeQ4K(const void* src, float* dst, std::size_t k) {
  const auto* base = static_cast<const std::uint8_t*>(src);
  for (std::size_t b = 0; b < k / 256; ++b) {
    const std::uint8_t* blk = base + b * kBlockQ4K;
    const float d = HalfToFloat(U16(blk)), dmin = HalfToFloat(U16(blk + 2));
    const std::uint8_t* scales = blk + 4;
    const std::uint8_t* qs = blk + 16;
    for (std::size_t j = 0; j < 8; ++j) {
      std::uint8_t sc, mn;
      ScaleMin(j, scales, sc, mn);
      const float dd = Mul(d, static_cast<float>(sc));
      const float dm = Mul(dmin, static_cast<float>(mn));
      const std::uint8_t* q = qs + (j / 2) * 32;
      for (std::size_t l = 0; l < 32; ++l) {
        const float v =
            static_cast<float>((j & 1U) ? (q[l] >> 4U) : (q[l] & 0x0FU));
        dst[b * 256 + j * 32 + l] = Mul(dd, v) - dm;
      }
    }
  }
}

// block_q5_K: d, dmin, scales[12], qh[32], qs[128].
void DequantizeQ5K(const void* src, float* dst, std::size_t k) {
  const auto* base = static_cast<const std::uint8_t*>(src);
  for (std::size_t b = 0; b < k / 256; ++b) {
    const std::uint8_t* blk = base + b * kBlockQ5K;
    const float d = HalfToFloat(U16(blk)), dmin = HalfToFloat(U16(blk + 2));
    const std::uint8_t* scales = blk + 4;
    const std::uint8_t* qh = blk + 16;
    const std::uint8_t* qs = blk + 48;
    for (std::size_t j = 0; j < 8; ++j) {
      std::uint8_t sc, mn;
      ScaleMin(j, scales, sc, mn);
      const float dd = Mul(d, static_cast<float>(sc));
      const float dm = Mul(dmin, static_cast<float>(mn));
      const std::uint8_t* q = qs + (j / 2) * 32;
      for (std::size_t l = 0; l < 32; ++l) {
        const unsigned low = (j & 1U) ? (q[l] >> 4U) : (q[l] & 0x0FU);
        const unsigned high = (qh[l] >> j) & 1U;
        dst[b * 256 + j * 32 + l] =
            Mul(dd, static_cast<float>(low | (high << 4U))) - dm;
      }
    }
  }
}

// block_q6_K: ql[128], qh[64], scales[16] (int8), d (f16).
void DequantizeQ6K(const void* src, float* dst, std::size_t k) {
  const auto* base = static_cast<const std::uint8_t*>(src);
  for (std::size_t b = 0; b < k / 256; ++b) {
    const std::uint8_t* blk = base + b * kBlockQ6K;
    const std::uint8_t* ql = blk;
    const std::uint8_t* qh = blk + 128;
    const auto* scales = reinterpret_cast<const std::int8_t*>(blk + 192);
    const float d = HalfToFloat(U16(blk + 208));
    for (std::size_t half = 0; half < 2; ++half) {
      for (std::size_t l = 0; l < 32; ++l) {
        const std::uint8_t h = qh[half * 32 + l];
        const std::uint8_t lo0 = ql[half * 64 + l],
                           lo1 = ql[half * 64 + 32 + l];
        const int q[4] = {
            static_cast<int>((lo0 & 0x0FU) | (((h >> 0U) & 3U) << 4U)) - 32,
            static_cast<int>((lo1 & 0x0FU) | (((h >> 2U) & 3U) << 4U)) - 32,
            static_cast<int>((lo0 >> 4U) | (((h >> 4U) & 3U) << 4U)) - 32,
            static_cast<int>((lo1 >> 4U) | (((h >> 6U) & 3U) << 4U)) - 32};
        for (std::size_t s = 0; s < 4; ++s) {
          const std::size_t scale_index = half * 8 + s * 2 + l / 16;
          const float ds = Mul(d, static_cast<float>(scales[scale_index]));
          dst[b * 256 + half * 128 + s * 32 + l] =
              Mul(ds, static_cast<float>(q[s]));
        }
      }
    }
  }
}

// block_q8_0: d (f16), qs[32] (int8).
void DequantizeQ8_0(const void* src, float* dst, std::size_t k) {
  const auto* base = static_cast<const std::uint8_t*>(src);
  for (std::size_t b = 0; b < k / 32; ++b) {
    const std::uint8_t* blk = base + b * kBlockQ8_0;
    const float d = HalfToFloat(U16(blk));
    for (std::size_t i = 0; i < 32; ++i)
      dst[b * 32 + i] =
          Mul(d, static_cast<float>(static_cast<std::int8_t>(blk[2 + i])));
  }
}

}  // namespace muse_glimmer
