// Shared helpers of the Muse-Glimmer vision tests. Own work (MIT). Test-only.
// Pattern and Noise are the C++ twins of tools/reference/vision_patterns.py
// (integer arithmetic only, so both languages produce the same bytes).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/sha256.hpp>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace muse_glimmer::vision::test {

inline std::vector<std::uint8_t> Pattern(std::size_t height, std::size_t width,
                                         std::int64_t salt) {
  std::vector<std::uint8_t> out(height * width * 3);
  for (std::int64_t y = 0; y < static_cast<std::int64_t>(height); ++y)
    for (std::int64_t x = 0; x < static_cast<std::int64_t>(width); ++x)
      for (std::int64_t c = 0; c < 3; ++c) {
        std::int64_t v =
            (x * 3 + y * 5 + c * 85 + salt * 17 + ((x / 7) ^ (y / 11)) * 29 +
             ((x * x + 3 * y * y + 7 * c + salt) % 23) * 4) %
            256;
        if (((x / 64) + (y / 48) + salt) % 2 == 1)
          v = 255 - v;
        out[(static_cast<std::size_t>(y) * width +
             static_cast<std::size_t>(x)) *
                3 +
            static_cast<std::size_t>(c)] = static_cast<std::uint8_t>(v);
      }
  return out;
}

inline std::vector<std::uint8_t> Noise(std::size_t height, std::size_t width,
                                       std::uint32_t seed) {
  std::vector<std::uint8_t> out(height * width * 3);
  std::uint32_t state = seed;
  for (auto& byte : out) {
    state = state * 1664525U + 1013904223U;
    byte = static_cast<std::uint8_t>(state >> 24);
  }
  return out;
}

inline std::vector<std::uint8_t> ReadBytes(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  return {std::istreambuf_iterator<char>(input), {}};
}

inline std::string ReadText(const std::filesystem::path& path) {
  const auto bytes = ReadBytes(path);
  return {bytes.begin(), bytes.end()};
}

inline std::string Sha256(std::span<const std::uint8_t> bytes) {
  return gufo::crypto::Sha256Hex(bytes);
}

// SHA-256 of FP32 values as little-endian bytes (numpy "<f4").
inline std::string Sha256Floats(std::span<const float> values) {
  std::vector<std::uint8_t> bytes(values.size() * 4);
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::uint32_t u = 0;
    std::memcpy(&u, &values[i], 4);
    for (int b = 0; b < 4; ++b)
      bytes[i * 4 + static_cast<std::size_t>(b)] =
          static_cast<std::uint8_t>(u >> (8 * b));
  }
  return Sha256(bytes);
}

struct Comparison {
  double relative_l2 = 0;
  double max_abs = 0;
  double mean_abs = 0;
};

inline Comparison Compare(std::span<const float> got,
                          std::span<const float> want) {
  if (got.size() != want.size())
    throw std::runtime_error("size mismatch: " + std::to_string(got.size()) +
                             " vs " + std::to_string(want.size()));
  double diff = 0, norm = 0, sum = 0, worst = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    diff += d * d;
    norm += static_cast<double>(want[i]) * want[i];
    sum += std::abs(d);
    worst = std::max(worst, std::abs(d));
  }
  Comparison c;
  c.relative_l2 = norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
  c.max_abs = worst;
  c.mean_abs = got.empty() ? 0 : sum / static_cast<double>(got.size());
  return c;
}

class Checker {
public:
  void Expect(bool condition, const std::string& what) {
    ++checks_;
    if (!condition) {
      ++failures_;
      std::cerr << "FAIL: " << what << "\n";
    }
  }
  template<typename F>
  void ExpectThrows(F&& f, const std::string& what) {
    bool threw = false;
    try {
      f();
    } catch (const std::exception&) {
      threw = true;
    }
    Expect(threw, what + " (expected an exception)");
  }
  int Finish(const char* name) const {
    std::cout << name << ": " << checks_ - failures_ << "/" << checks_
              << " checks passed\n";
    return failures_ == 0 ? 0 : 1;
  }

private:
  std::size_t checks_ = 0;
  std::size_t failures_ = 0;
};

}  // namespace muse_glimmer::vision::test
