// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/families/qwen/hip_common/quant_ops.hpp (lines 1-235, 424-433,
//   456-691: block layouts, GetQKScaleMin, SubBytes, QuantSub16,
//   LoadQuantWords16, DecodeQuantSub16, QuantRowBytes, QuantBlockElement).
// Changes for the Muse-Glimmer extension:
// - cut to Q8_0, Q4_K, Q5_K and Q6_K (Q3_K, Q8_K, IQ4_NL, IQ4_XS, IQ3_S, their
//   tables and the per-element Q5KValue/Q6KValue removed);
// - namespace muse_glimmer::gufo_kernels; a local GgmlType mirror with the
//   ggml type codes instead of Gufo's internal gguf_reader.hpp;
// - host and device compilable (__host__ __device__ under HIP, plain inline
//   functions and an IEEE binary16 shim otherwise), so the CPU test
//   muse_glimmer.gguf_kquant_cpu runs exactly this decode on the host;
// - the ENGINE_ENABLE_HIP guard removed; `#pragma unroll` spelled
//   MUSE_KQ_UNROLL so GCC compiles the header without warnings.
// - DecodeCompactQ4 reads a verified layer repacked at upload.
// - UniformQ4 skips redundant scale-field extraction after a complete
//   scan of the Muse-Glimmer 1.5 target. Generic decoding is unchanged.
#ifndef MUSE_GLIMMER_GUFO_KERNELS_QUANT_BLOCKS_HPP_
#define MUSE_GLIMMER_GUFO_KERNELS_QUANT_BLOCKS_HPP_

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define MUSE_KQ_FN __host__ __device__ inline
#else
#define MUSE_KQ_FN inline
#endif
// `#pragma unroll` for the compilers that know it (GCC builds the CPU test).
#if defined(__HIPCC__) || defined(__clang__)
#define MUSE_KQ_UNROLL _Pragma("unroll")
#else
#define MUSE_KQ_UNROLL
#endif

namespace muse_glimmer::gufo_kernels {

// The ggml type codes of the formats kept here (gguf_reader.hpp GgmlType).
enum class GgmlType : std::uint16_t {
  kF32 = 0,
  kQ8_0 = 8,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
};

namespace core {
using ::muse_glimmer::gufo_kernels::GgmlType;
}

#if defined(__HIPCC__)
using KqHalf = __half;
MUSE_KQ_FN float KqHalfToFloat(KqHalf value) noexcept {
  return __half2float(value);
}
#else
// IEEE binary16 storage on the host; conversion is exact.
struct KqHalf {
  std::uint16_t bits;
};
inline float KqHalfToFloat(KqHalf value) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(value.bits & 0x8000U)
                             << 16U;
  const std::uint32_t exponent = (value.bits >> 10U) & 0x1FU;
  std::uint32_t mantissa = value.bits & 0x3FFU;
  std::uint32_t bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      int shift = 0;
      while ((mantissa & 0x400U) == 0) {
        mantissa <<= 1U;
        ++shift;
      }
      mantissa &= 0x3FFU;
      bits = sign | (static_cast<std::uint32_t>(113 - shift) << 23U) |
             (mantissa << 13U);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7F800000U | (mantissa << 13U);
  } else {
    bits = sign | ((exponent + 112U) << 23U) | (mantissa << 13U);
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}
#endif

// block_q8_0 layout: {__half d; int8_t qs[32];}, 34 bytes, QK=32.
constexpr std::size_t kQ8_0BlockSize = 32;

struct Q8_0Block {
  KqHalf d;
  std::int8_t qs[kQ8_0BlockSize];
};
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

// block_q5_K layout ({half d; half dmin; uint8 scales[12]; uint8 qh[32];
// uint8 qs[128]; }, 176 bytes, QK_K=256).
constexpr std::size_t kQ5KBlockSize = 256;

struct Q5KBlock {
  KqHalf d;
  KqHalf dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q5KBlock) == 176, "block_q5_K must be 176 bytes");

// block_q6_K layout ({uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d;
// }, 210 bytes, QK_K=256).
constexpr std::size_t kQ6KBlockSize = 256;

struct Q6KBlock {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  KqHalf d;
};
static_assert(sizeof(Q6KBlock) == 210, "block_q6_K must be 210 bytes");

// block_q4_K layout ({half d; half dmin; uint8 scales[12]; uint8 qs[128];},
// 144 bytes, QK_K=256). Eight 32-wide sub-blocks, each with a 6-bit scale and
// a 6-bit minimum: value = d*sc*q - dmin*m.
constexpr std::size_t kQ4KBlockSize = 256;

struct Q4KBlock {
  KqHalf d;
  KqHalf dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

MUSE_KQ_FN std::size_t QuantBlockBytes(core::GgmlType t) {
  switch (t) {
    case core::GgmlType::kQ8_0:
      return sizeof(Q8_0Block);
    case core::GgmlType::kQ5_K:
      return sizeof(Q5KBlock);
    case core::GgmlType::kQ6_K:
      return sizeof(Q6KBlock);
    case core::GgmlType::kQ4_K:
      return sizeof(Q4KBlock);
    default:
      return 0;
  }
}

MUSE_KQ_FN std::size_t QuantBlockQK(core::GgmlType t) {
  switch (t) {
    case core::GgmlType::kQ8_0:
      return kQ8_0BlockSize;
    case core::GgmlType::kQ5_K:
      return kQ5KBlockSize;
    case core::GgmlType::kQ6_K:
      return kQ6KBlockSize;
    case core::GgmlType::kQ4_K:
      return kQ4KBlockSize;
    default:
      return 0;
  }
}

// Unpack the (scale, minimum) pair for Q4_K/Q5_K from the packed 12-byte
// scales array. index 0..7; mirrors CPU GetQ4ScaleMin in ggml_dequant.cpp.
template<bool SharedScales = false>
MUSE_KQ_FN void GetQKScaleMin(std::size_t index, const std::uint8_t* packed,
                              std::uint8_t& sc, std::uint8_t& m) noexcept {
  // Batched projections amortize one extra byte load across token rows and
  // benefit from avoiding divergent execution of the two encodings. Scalar
  // GEMV keeps the fewer-load spelling.
  if constexpr (SharedScales) {
    const std::size_t base = index & 3U;
    const unsigned low = packed[base];
    const unsigned middle = packed[base + 4];
    const unsigned high = packed[base + 8];
    const unsigned upper_mask = 0U - static_cast<unsigned>(index >> 2U);
    const unsigned lower_scale = low & 63U;
    const unsigned upper_scale = (high & 15U) | ((low >> 6U) << 4U);
    const unsigned lower_minimum = middle & 63U;
    const unsigned upper_minimum = (high >> 4U) | ((middle >> 6U) << 4U);
    sc = static_cast<std::uint8_t>(lower_scale ^
                                   ((lower_scale ^ upper_scale) & upper_mask));
    m = static_cast<std::uint8_t>(lower_minimum ^
                                  ((lower_minimum ^ upper_minimum) & upper_mask));
    return;
  }
  if (index < 4) {
    sc = packed[index] & 0x3FU;
    m = packed[index + 4] & 0x3FU;
    return;
  }
  sc = static_cast<std::uint8_t>((packed[index + 4] & 0x0FU) |
                                 ((packed[index - 4] >> 6U) << 4U));
  m = static_cast<std::uint8_t>((packed[index + 4] >> 4U) |
                                ((packed[index] >> 6U) << 4U));
}

/// Byte-wise subtraction of a small constant from four packed bytes.
/// Setting bit 7 of every byte first stops a borrow from crossing into the next
/// byte, and the final XOR removes it again, so each byte independently becomes
/// its two's-complement value. Every use here feeds a value that is known to
/// fit in int8 after the subtraction.
MUSE_KQ_FN std::uint32_t SubBytes(std::uint32_t v, std::uint32_t bias) noexcept {
  return ((v | 0x80808080U) - bias) ^ 0x80808080U;
}

// One 16-element sub-block decoded into int8 codes plus an affine pair, so
// that
//
//     w[j] = scale * code[j] - offset      for j in [0, 16)
//
// Sixteen is the smallest scale group any of these formats uses (Q6_K carries
// one scale per sixteen elements, the rest per thirty-two or per
// super-block). `offset` is non-zero only for the two formats that encode an
// explicit minimum (Q4_K and Q5_K); everything else is symmetric.
struct QuantSub16 {
  union {
    std::int8_t q[16];
    std::uint32_t w[4];
  };
  float scale;
  float offset;
};

#if defined(__HIPCC__)
// Compact Q4_K retains the original row stride. Each row starts with K/2
// code bytes (8 uint4 packets per group), followed by K/256 float2 factors.
// The explicit 32-bit vector indices keep all three waves resident on
// gfx1151. The caller validates 16-byte alignment and 32-bit byte offsets.
__device__ __forceinline__ void DecodeCompactQ4(const void* weights,
                                                unsigned row_bytes_offset,
                                                unsigned k, unsigned sub,
                                                QuantSub16& out) {
  const unsigned group = sub / 16;
  const unsigned packet = (sub / 4 % 4) * 2 + sub % 2;
  const auto payload = static_cast<const uint4*>(
      weights)[row_bytes_offset / 16 + group * 8 + packet];
  const auto factors = static_cast<const float2*>(
      weights)[row_bytes_offset / 8 + k / 16 + group];
  const unsigned shift = (sub & 2u) * 2u;
  out.w[0] = (payload.x >> shift) & 0x0f0f0f0fu;
  out.w[1] = (payload.y >> shift) & 0x0f0f0f0fu;
  out.w[2] = (payload.z >> shift) & 0x0f0f0f0fu;
  out.w[3] = (payload.w >> shift) & 0x0f0f0f0fu;
  out.scale = factors.x;
  out.offset = factors.y;
}
#endif

/// Loads sixteen consecutive weight bytes as four 32-bit words. Quant blocks
/// are not word aligned (block_q4_K is 144 bytes, block_q6_K 210), so this must
/// go through memcpy rather than a reinterpreting load.
MUSE_KQ_FN void LoadQuantWords16(const std::uint8_t* __restrict__ src,
                                 std::uint32_t out[4]) noexcept {
  __builtin_memcpy(out, src, 16);
}

/// Decodes the `sub16`-th 16-element sub-block of the row starting at `row`.
/// `row` must point at the first block of the row for `type`.
template<bool SharedScales = false, bool UniformQ4 = false>
MUSE_KQ_FN void DecodeQuantSub16(core::GgmlType type,
                                 const void* __restrict__ row,
                                 std::size_t sub16, QuantSub16& out) noexcept {
  out.offset = 0.0F;
  switch (type) {
    case core::GgmlType::kQ8_0: {
      const auto& blk = static_cast<const Q8_0Block*>(row)[sub16 / 2];
      const std::size_t base = (sub16 % 2) * 16;
MUSE_KQ_UNROLL
      for (int j = 0; j < 16; ++j) {
        out.q[j] = blk.qs[base + j];
      }
      out.scale = KqHalfToFloat(blk.d);
      return;
    }
    case core::GgmlType::kQ4_K: {
      const auto& blk = static_cast<const Q4KBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t base = ((sb32 / 2) * 32) + ((sub16 % 2) * 16);
      const unsigned shift = 4U * static_cast<unsigned>(sb32 & 1U);
      std::uint32_t packed[4];
      LoadQuantWords16(blk.qs + base, packed);
MUSE_KQ_UNROLL
      for (int i = 0; i < 4; ++i) {
        out.w[i] = (packed[i] >> shift) & 0x0F0F0F0FU;
      }
      std::uint8_t sc = 0;
      std::uint8_t m = 0;
      // Muse-Glimmer 1.5 only, after scanning every block at upload.
      if constexpr (UniformQ4) {
        sc = blk.scales[0] & 63U;
        m = blk.scales[4] & 63U;
      } else {
        GetQKScaleMin<SharedScales>(sb32, blk.scales, sc, m);
      }
      out.scale = KqHalfToFloat(blk.d) * static_cast<float>(sc);
      out.offset = KqHalfToFloat(blk.dmin) * static_cast<float>(m);
      return;
    }
    case core::GgmlType::kQ5_K: {
      const auto& blk = static_cast<const Q5KBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t lane0 = (sub16 % 2) * 16;
      const std::size_t base = ((sb32 / 2) * 32) + lane0;
      const unsigned shift = ((sb32 % 2) == 0) ? 0U : 4U;
      std::uint32_t packed[4];
      std::uint32_t high[4];
      LoadQuantWords16(blk.qs + base, packed);
      LoadQuantWords16(blk.qh + lane0, high);
MUSE_KQ_UNROLL
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t low = (packed[i] >> shift) & 0x0F0F0F0FU;
        const std::uint32_t bit =
            (high[i] >> static_cast<unsigned>(sb32)) & 0x01010101U;
        out.w[i] = low | (bit << 4U);
      }
      std::uint8_t sc = 0;
      std::uint8_t m = 0;
      GetQKScaleMin<SharedScales>(sb32, blk.scales, sc, m);
      out.scale = KqHalfToFloat(blk.d) * static_cast<float>(sc);
      out.offset = KqHalfToFloat(blk.dmin) * static_cast<float>(m);
      return;
    }
    case core::GgmlType::kQ6_K: {
      const auto& blk = static_cast<const Q6KBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t half = sb32 / 4;
      const std::size_t segment = sb32 % 4;
      const std::size_t lane0 = (sub16 % 2) * 16;
      const std::size_t ql_base =
          (half * 64) + (((segment & 1U) != 0U) ? 32 : 0);
      const unsigned ql_shift = (segment >= 2) ? 4U : 0U;
      const unsigned qh_shift = 2U * static_cast<unsigned>(segment);
      std::uint32_t low_bits[4];
      std::uint32_t high_bits[4];
      LoadQuantWords16(blk.ql + ql_base + lane0, low_bits);
      LoadQuantWords16(blk.qh + (half * 32) + lane0, high_bits);
MUSE_KQ_UNROLL
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t low = (low_bits[i] >> ql_shift) & 0x0F0F0F0FU;
        const std::uint32_t high = (high_bits[i] >> qh_shift) & 0x03030303U;
        // Each byte is 0..63 here, so the biased subtract lands in [-32, 31].
        out.w[i] = SubBytes(low | (high << 4U), 0x20202020U);
      }
      const std::size_t scale_index = (half * 8) + (segment * 2) + (sub16 % 2);
      out.scale =
          KqHalfToFloat(blk.d) * static_cast<float>(blk.scales[scale_index]);
      return;
    }
    default:
      break;
  }
MUSE_KQ_UNROLL
  for (int i = 0; i < 4; ++i) {
    out.w[i] = 0;
  }
  out.scale = 0.0F;
}

/// Bytes occupied by one logical row of `k` elements in `type`.
MUSE_KQ_FN std::size_t QuantRowBytes(core::GgmlType type,
                                     std::size_t k) noexcept {
  const std::size_t qk = QuantBlockQK(type);
  return (qk == 0) ? 0 : ((k / qk) * QuantBlockBytes(type));
}

/// Single-element dequantization for any DecodeQuantSub16-backed format.
/// `row` points at the first block of the row that contains `index`.
MUSE_KQ_FN float QuantBlockElement(core::GgmlType type,
                                   const void* __restrict__ row,
                                   std::size_t index) noexcept {
  QuantSub16 sub;
  DecodeQuantSub16(type, row, index / 16, sub);
  return (sub.scale * static_cast<float>(sub.q[index % 16])) - sub.offset;
}

}  // namespace muse_glimmer::gufo_kernels

#endif  // MUSE_GLIMMER_GUFO_KERNELS_QUANT_BLOCKS_HPP_
