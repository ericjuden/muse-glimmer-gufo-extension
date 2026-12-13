// Own work (MIT); donor and changes are named in dflash_dequant.hpp.
#include "dflash_dequant.hpp"

#include <cmath>
#include <cstring>

namespace muse_glimmer::draft_testing {
namespace {

#pragma pack(push, 1)
struct BlockQ4K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
struct BlockQ6K {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  std::uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4K) == kQ4KBlockBytes);
static_assert(sizeof(BlockQ6K) == kQ6KBlockBytes);

void ScaleMin(std::size_t index, const std::uint8_t* packed, std::uint8_t& scale,
              std::uint8_t& minimum) {
  if (index < 4) {
    scale = packed[index] & 0x3FU;
    minimum = packed[index + 4] & 0x3FU;
    return;
  }
  scale = static_cast<std::uint8_t>((packed[index + 4] & 0x0FU) |
                                    ((packed[index - 4] >> 6U) << 4U));
  minimum = static_cast<std::uint8_t>((packed[index + 4] >> 4U) |
                                      ((packed[index] >> 6U) << 4U));
}

float Q4Value(const BlockQ4K& block, std::size_t index) {
  const std::size_t group = index / 32;
  const std::size_t pair = group / 2;
  const std::size_t lane = index % 32;
  const std::uint8_t packed = block.qs[pair * 32 + lane];
  const std::uint8_t quant = (group & 1U) ? packed >> 4U : packed & 0x0FU;
  std::uint8_t scale = 0;
  std::uint8_t minimum = 0;
  ScaleMin(group, block.scales, scale, minimum);
  return HalfToFloat(block.d) * static_cast<float>(scale) *
             static_cast<float>(quant) -
         HalfToFloat(block.dmin) * static_cast<float>(minimum);
}

float Q6Value(const BlockQ6K& block, std::size_t index) {
  const std::size_t half = index / 128;
  const std::size_t within = index % 128;
  const std::size_t segment = within / 32;
  const std::size_t lane = within % 32;
  const std::size_t ql_base = half * 64;
  const std::uint8_t qh = block.qh[half * 32 + lane];
  std::uint8_t low = 0;
  std::uint8_t high = 0;
  switch (segment) {
    case 0:
      low = block.ql[ql_base + lane] & 0x0FU;
      high = qh & 0x03U;
      break;
    case 1:
      low = block.ql[ql_base + 32 + lane] & 0x0FU;
      high = (qh >> 2U) & 0x03U;
      break;
    case 2:
      low = block.ql[ql_base + lane] >> 4U;
      high = (qh >> 4U) & 0x03U;
      break;
    default:
      low = block.ql[ql_base + 32 + lane] >> 4U;
      high = (qh >> 6U) & 0x03U;
      break;
  }
  const std::size_t scale_index = half * 8 + lane / 16 + segment * 2;
  const int quant = static_cast<int>((high << 4U) | low) - 32;
  return HalfToFloat(block.d) * static_cast<float>(block.scales[scale_index]) *
         static_cast<float>(quant);
}

}  // namespace

float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
  const std::uint32_t exponent = (h >> 10U) & 0x1FU;
  const std::uint32_t mantissa = h & 0x3FFU;
  if (exponent == 0) {
    const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    return (h & 0x8000U) ? -magnitude : magnitude;
  }
  std::uint32_t bits = 0;
  if (exponent == 31)
    bits = sign | 0x7F800000U | (mantissa << 13U);
  else
    bits = sign | ((exponent + 112U) << 23U) | (mantissa << 13U);
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof value);
  return value;
}

void DequantizeQ4K(const void* blocks, float* out, std::size_t elements) {
  const auto* b = static_cast<const BlockQ4K*>(blocks);
  const std::size_t count = elements / kKQuantBlockElements;
  for (std::size_t i = 0; i < count; ++i) {
    BlockQ4K block;
    std::memcpy(&block, b + i, sizeof block);
    for (std::size_t j = 0; j < kKQuantBlockElements; ++j)
      out[i * kKQuantBlockElements + j] = Q4Value(block, j);
  }
}

void DequantizeQ6K(const void* blocks, float* out, std::size_t elements) {
  const auto* b = static_cast<const BlockQ6K*>(blocks);
  const std::size_t count = elements / kKQuantBlockElements;
  for (std::size_t i = 0; i < count; ++i) {
    BlockQ6K block;
    std::memcpy(&block, b + i, sizeof block);
    for (std::size_t j = 0; j < kKQuantBlockElements; ++j)
      out[i * kKQuantBlockElements + j] = Q6Value(block, j);
  }
}

}  // namespace muse_glimmer::draft_testing
