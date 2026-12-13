// Test-only stand-in for the target's embedding table and head, for the tiny
// DFlash drafter: both are regenerated from splitmix64 streams that
// tools/reference/make_tiny_dflash.py uses too, so nothing is stored. Own work
// (MIT). Header-only, HIP-free.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "muse_glimmer/draft/drafter.hpp"

namespace muse_glimmer::testing {

inline constexpr std::size_t kTinyVocab = 512;
inline constexpr std::size_t kTinyHidden = 256;
inline constexpr std::uint64_t kStreamEmbed = 1, kStreamHead = 2,
                               kStreamTaps = 3;

inline std::uint64_t SplitMix64(std::uint64_t x) {
  std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// (h >> 40 - 2^23) / 2^23 * scale in float32, exactly as the Python side.
inline float StreamValue(std::uint64_t stream, std::uint64_t index,
                         float scale) {
  const std::uint64_t h = SplitMix64((stream << 40) + index);
  const auto v = static_cast<std::int64_t>(h >> 40) - (std::int64_t{1} << 23);
  return static_cast<float>(v) / 8388608.0F * scale;
}

// Context features of positions [first, first + count): [count][layers][256].
inline std::vector<float> TinyFeatures(std::size_t first, std::size_t count,
                                       std::size_t layers) {
  std::vector<float> rows(count * layers * kTinyHidden);
  for (std::size_t i = 0; i < rows.size(); ++i)
    rows[i] = StreamValue(kStreamTaps, first * layers * kTinyHidden + i, 3.0F);
  return rows;
}

class TinyDraftHost final : public DraftHost {
public:
  std::vector<float> EmbedRows(std::span<const TokenId> ids) override {
    std::vector<float> rows(ids.size() * kTinyHidden);
    for (std::size_t r = 0; r < ids.size(); ++r) {
      if (ids[r] < 0 || static_cast<std::size_t>(ids[r]) >= kTinyVocab)
        throw std::invalid_argument("tiny host: id outside the vocabulary");
      for (std::size_t d = 0; d < kTinyHidden; ++d)
        rows[r * kTinyHidden + d] = StreamValue(
            kStreamEmbed, static_cast<std::size_t>(ids[r]) * kTinyHidden + d,
            1.0F);
    }
    return rows;
  }

  std::vector<TokenId> HeadArgmax(std::span<const float> normed_rows,
                                  std::size_t n_rows) override {
    if (normed_rows.size() != n_rows * kTinyHidden)
      throw std::invalid_argument("tiny host: row size");
    std::vector<TokenId> ids(n_rows);
    for (std::size_t r = 0; r < n_rows; ++r) {
      double best = 0.0;
      TokenId best_id = -1;
      for (std::size_t j = 0; j < kTinyVocab; ++j) {
        double sum = 0.0;
        for (std::size_t d = 0; d < kTinyHidden; ++d)
          sum += static_cast<double>(normed_rows[r * kTinyHidden + d]) *
                 static_cast<double>(
                     StreamValue(kStreamHead, j * kTinyHidden + d, 1.0F));
        if (best_id < 0 || sum > best) {
          best = sum;
          best_id = static_cast<TokenId>(j);
        }
      }
      ids[r] = best_id;
    }
    return ids;
  }
};

}  // namespace muse_glimmer::testing
