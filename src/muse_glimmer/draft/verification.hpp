// SPDX-License-Identifier: MIT
// Muse DFlash-2 confidence and verification width. See docs/DFLASH2.md for
// the measured projection costs and links to the Gufo and Meta algorithms.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "muse_glimmer/draft/dflash_files.hpp"

namespace muse_glimmer::draft_verify {

// Keep the existing int32 transfer and its negative error sentinel. The
// selected token occupies bits 0..17, its probability bits 18..30.
inline constexpr std::uint32_t kIdBits = 18;
inline constexpr std::uint32_t kIdMask = (1U << kIdBits) - 1;
inline constexpr std::uint32_t kScale = (1U << 13) - 1;
static_assert(DflashConfig::kVocab <= kIdMask + 1);
static_assert(((kScale << kIdBits) | kIdMask) ==
              std::numeric_limits<std::int32_t>::max());

#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__
#endif
    inline std::int32_t Pack(std::uint32_t id, float probability) {
  if (id >= DflashConfig::kVocab || !(probability >= 0.F && probability <= 1.F))
    return -1;
  const auto q = static_cast<std::uint32_t>(probability * kScale + 0.5F);
  return static_cast<std::int32_t>((q << kIdBits) | id);
}

// Each price is the measured projection time (including the head) plus
// 35 ms of common work in a full draft cycle on gfx1151. Fixed estimates
// keep the choice independent of clock speed and overlapping requests.
struct WidthCost {
  std::size_t proposals;
  double fp32_ms;
  double int8_ms;
};
inline constexpr std::array<WidthCost, 5> kCosts{{
    {3, 103.2, 100.9},
    {4, 105.6, 103.0},
    {7, 116.5, 108.2},
    {8, 130.7, 110.3},
    {15, 150.6, 115.9},
}};

// The drafter has already run. The target will verify the anchor and a
// prefix. Within a physical launch width each additional row is free in
// this model, so compare just its longest available prefix. The anchor
// emits one token, then each surviving prefix emits one more. Decode every
// word, even if a shorter prefix wins, to catch invalid tail scores.
inline std::size_t UnpackAndChoose(std::span<std::int32_t> words, bool w4a8) {
  if (words.empty() || words.size() > kCosts.back().proposals)
    throw std::invalid_argument("DFlash-2: invalid verification block size");
  std::size_t best = 0, shape = 0;
  double survival = 1, expected = 1, best_rate = 0;
  for (std::size_t i = 0; i < words.size(); ++i) {
    const auto bits = static_cast<std::uint32_t>(words[i]);
    const auto id = bits & kIdMask;
    if (words[i] < 0 || id >= DflashConfig::kVocab)
      throw std::runtime_error("DFlash-2: invalid packed proposal");
    words[i] = static_cast<std::int32_t>(id);
    survival *= static_cast<double>(bits >> kIdBits) / kScale;
    expected += survival;
    const auto& cost = kCosts[shape];
    if (i + 1 != cost.proposals && i + 1 != words.size())
      continue;
    const double rate = expected / (w4a8 ? cost.int8_ms : cost.fp32_ms);
    if (rate > best_rate) {
      best_rate = rate;
      best = i + 1;
    }
    ++shape;
  }
  return best;
}

}  // namespace muse_glimmer::draft_verify
