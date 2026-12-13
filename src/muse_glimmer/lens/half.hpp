// SPDX-License-Identifier: Apache-2.0
// Taken from mecattaf/qwen38-jlens-gufo-extension @ 19012d1
// (src/jlens/half.hpp); namespace changed. IEEE binary16 bits to float. Header
// only; used by the reference readout and tests.
#ifndef MUSE_GLIMMER_LENS_HALF_HPP_
#define MUSE_GLIMMER_LENS_HALF_HPP_

#include <bit>
#include <cstdint>

namespace muse_glimmer::lens {

inline float HalfToFloat(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
  std::uint32_t exp = (h >> 10) & 0x1FU;
  std::uint32_t man = h & 0x3FFU;
  std::uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {  // subnormal half: normalise
      exp = 127 - 15 + 1;
      while ((man & 0x400U) == 0) {
        man <<= 1;
        --exp;
      }
      man &= 0x3FFU;
      bits = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  return std::bit_cast<float>(bits);
}

}  // namespace muse_glimmer::lens

#endif  // MUSE_GLIMMER_LENS_HALF_HPP_
