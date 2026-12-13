// Muse-Glimmer BF16 rounding points, shared by the host (CPU tests, tables)
// and the device kernels. Own work (MIT). The BF16 round-to-nearest-even with
// a quiet-NaN case is the same bit expression as
// mecattaf/hy-memory-gufo-extension 8f420cae src/hymemory/native_ops.hip
// (Round/Read; same author). The elementwise formulas are the ones CPU torch
// evaluates for a bfloat16 tensor in the transformers 5.17.0 muse_glimmer
// graph (specification only, no code copied):
//   silu(x)    = x / (1 + exp(-x))          rounded once to BF16
//   sigmoid(x) = 1 / (1 + exp(-x))          rounded once to BF16
//   softcap(h) = ((h * m) / c).tanh() * c   rounded to BF16 after each step
// HIP-free: no HIP header is included here; under hipcc the functions are
// also callable on the device. Every file that includes this one for device
// code must be built with -ffp-contract=off (extension.cmake).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP__)
#define MUSE_HD __host__ __device__
#else
#define MUSE_HD
#endif

namespace muse_glimmer::numerics {

using Bf16 = std::uint16_t;

MUSE_HD inline float ReadBf16(Bf16 value) {
  return __builtin_bit_cast(float, static_cast<std::uint32_t>(value) << 16);
}

// Round to nearest, ties to even; NaN stays a quiet NaN of the same sign.
MUSE_HD inline Bf16 RoundBf16(float value) {
  const auto bits = __builtin_bit_cast(std::uint32_t, value);
  if ((bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<Bf16>((bits >> 16) | 0x40U);
  return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

MUSE_HD inline float RoundedBf16(float value) {
  return ReadBf16(RoundBf16(value));
}

MUSE_HD inline bool IsNanBf16(Bf16 value) {
  return (value & 0x7fffU) > 0x7f80U;
}

// The formulas with their transcendental value passed in, so a test can ask
// whether a mismatch is explained by a one-ulp difference of exp or tanh.
MUSE_HD inline Bf16 SiluFromExp(float x, float exp_neg_x) {
  return RoundBf16(x / (1.F + exp_neg_x));
}
MUSE_HD inline Bf16 SigmoidFromExp(float exp_neg_x) {
  return RoundBf16(1.F / (1.F + exp_neg_x));
}
// Steps 1-2 of the softcap: the argument of tanh, already BF16-rounded.
MUSE_HD inline float SoftcapTanhArgument(Bf16 head, float multiplier,
                                         float cap) {
  const float scaled = RoundedBf16(ReadBf16(head) * multiplier);
  return RoundedBf16(scaled / cap);
}
// Steps 3-4 from tanh's FP32 value.
MUSE_HD inline Bf16 SoftcapFromTanh(float tanh_value, float cap) {
  return RoundBf16(RoundedBf16(tanh_value) * cap);
}

MUSE_HD inline Bf16 SiluBf16(Bf16 x) {
  const float v = ReadBf16(x);
  return SiluFromExp(v, expf(-v));
}
MUSE_HD inline Bf16 SigmoidBf16(Bf16 x) {
  return SigmoidFromExp(expf(-ReadBf16(x)));
}
MUSE_HD inline Bf16 SoftcapBf16(Bf16 head, float multiplier, float cap) {
  return SoftcapFromTanh(tanhf(SoftcapTanhArgument(head, multiplier, cap)),
                         cap);
}

// ---- host only ------------------------------------------------------------

// Argmax with the lowest index on ties; NaN entries never win. -1 when every
// entry is NaN or the span is empty.
inline std::int32_t ArgmaxLowest(std::span<const float> values) {
  std::int32_t best = -1;
  float best_value = 0.F;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float v = values[i];
    if (std::isnan(v))
      continue;
    if (best < 0 || v > best_value) {
      best = static_cast<std::int32_t>(i);
      best_value = v;
    }
  }
  return best;
}

// The `k` largest values in descending order, lowest index first on ties.
inline std::vector<std::pair<std::int32_t, float>> TopKLowest(
    std::span<const float> values, std::size_t k) {
  std::vector<std::pair<std::int32_t, float>> top;
  if (!k)
    return top;
  const auto better = [](const std::pair<std::int32_t, float>& a,
                         const std::pair<std::int32_t, float>& b) {
    return a.second > b.second || (a.second == b.second && a.first < b.first);
  };
  top.reserve(k + 1);
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (std::isnan(values[i]))
      continue;
    const std::pair<std::int32_t, float> entry{static_cast<std::int32_t>(i),
                                               values[i]};
    if (top.size() == k && !better(entry, top.back()))
      continue;
    top.insert(std::upper_bound(top.begin(), top.end(), entry, better), entry);
    if (top.size() > k)
      top.pop_back();
  }
  return top;
}

// The inverse RoPE frequencies of transformers' default RoPE:
// 1 / (theta ** (arange(0, dim, 2) / dim)) in FP32. The power is evaluated in
// double and rounded once (a correctly rounded FP32 power), then the FP32
// reciprocal. tests/fixtures/engine_tables.safetensors holds the values torch
// computes; muse_glimmer.engine_numerics compares them.
inline std::vector<float> RopeInverseFrequencies(std::size_t dim,
                                                 double theta) {
  if (!dim || dim % 2 || !(theta > 0.0))
    throw std::invalid_argument("invalid RoPE dimension or theta");
  std::vector<float> inverse(dim / 2);
  for (std::size_t i = 0; i < inverse.size(); ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
    const auto power = static_cast<float>(std::pow(theta, double(exponent)));
    inverse[i] = 1.F / power;
  }
  return inverse;
}

// FP32 angle position * inverse[i], its cos and sin rounded to BF16, as the
// rotary module's FP32 matmul, cos()/sin() and cast to the activation dtype.
// Tables are [positions][dim / 2]; the second half of each head row uses the
// same values (the module concatenates the frequencies twice).
inline void RopeTables(std::span<const float> inverse, std::size_t positions,
                       std::vector<Bf16>& cos_table,
                       std::vector<Bf16>& sin_table) {
  const auto half = inverse.size();
  cos_table.resize(positions * half);
  sin_table.resize(positions * half);
  for (std::size_t p = 0; p < positions; ++p)
    for (std::size_t i = 0; i < half; ++i) {
      const float angle = static_cast<float>(p) * inverse[i];
      cos_table[p * half + i] = RoundBf16(std::cos(angle));
      sin_table[p * half + i] = RoundBf16(std::sin(angle));
    }
}

// head_dim ** -0.5 as Python evaluates it (double), then used as an FP32
// scalar against a BF16 tensor.
inline float AttentionScale(std::size_t head_dim) {
  return static_cast<float>(std::pow(static_cast<double>(head_dim), -0.5));
}

}  // namespace muse_glimmer::numerics
