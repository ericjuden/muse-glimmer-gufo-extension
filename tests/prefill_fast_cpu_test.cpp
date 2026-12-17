// muse_glimmer.prefill_fast_cpu (CPU, own work, MIT): the host side of the
// fast prefill route (docs/MODEL-CONTRACTS.md, "Fast prefill").
//
//   prefill_fast_cpu_test TINY_DIR   the rounding of the dequantized weights
//                                    on hand-built blocks and on every
//                                    (type, shape) class of the tiny GGUF;
//                                    the fast append split, the memory
//                                    claim, the option parser and the stage
//                                    timers
//   prefill_fast_cpu_test --real     the rounding on every (type, shape)
//                                    class of the real GGUF
//                                    (GUFO_MUSE_GLIMMER_GGUF_FILE, else the
//                                    directory GUFO_MUSE_GLIMMER_GGUF; exit 77
//                                    when neither is set)
//
// Rounding check: for every element, the BF16 the device kernel writes
// (prefill_fast_decode.hpp DecodeSixteenBf16, the same function compiled for
// the host) must equal RoundBf16 (numerics.hpp) of the vendored CPU
// dequantizer's FP32 value (third_party/gufo-qwen-kernels ggml_dequant.cpp,
// bit-equal to llama.cpp b11719 by muse_glimmer.gguf_kquant_cpu). FMA
// contraction is off in this file and in the oracle (extension.cmake), as in
// the device build of the kernel.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/gguf_profile.hpp"
#include "muse_glimmer/gguf/hip/prefill_fast_decode.hpp"
#include "muse_glimmer/gguf/prefill_route.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "third_party/gufo-qwen-kernels/ggml_dequant.hpp"

namespace {
namespace fs = std::filesystem;
using namespace muse_glimmer;
namespace plan = muse_glimmer::gguf_plan;
namespace oracle = muse_glimmer::gufo_quant;
namespace nm = muse_glimmer::numerics;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

void OracleRow(QuantType type, const std::uint8_t* x, float* y, std::size_t k) {
  switch (type) {
    case QuantType::kQ8_0:
      return oracle::DequantizeQ8_0(x, y, k);
    case QuantType::kQ4_K:
      return oracle::DequantizeQ4_K(x, y, k);
    case QuantType::kQ5_K:
      return oracle::DequantizeQ5_K(x, y, k);
    case QuantType::kQ6_K:
      return oracle::DequantizeQ6_K(x, y, k);
    case QuantType::kF32:
      std::memcpy(y, x, k * sizeof(float));
      return;
  }
  throw std::invalid_argument("oracle: unknown type");
}

struct RowStats {
  std::size_t elements = 0, mismatches = 0, nonzero_rounded = 0;
};

// Every element of `rows` stored rows of width k: the kernel's BF16 against
// RoundBf16 of the oracle.
RowStats CheckRows(QuantType type, const std::uint8_t* bytes, std::size_t rows,
                   std::size_t k) {
  RowStats stats;
  const auto row_bytes = RowBytes(type, k);
  std::vector<float> want(k);
  for (std::size_t r = 0; r < rows; ++r) {
    const auto* row = bytes + r * row_bytes;
    OracleRow(type, row, want.data(), k);
    for (std::size_t sub = 0; sub < k / 16; ++sub) {
      nm::Bf16 got[16];
      prefill_fast::DecodeSixteenBf16(type, row, sub, got);
      for (int j = 0; j < 16; ++j) {
        const float value = want[sub * 16 + static_cast<std::size_t>(j)];
        const auto expected = nm::RoundBf16(value);
        ++stats.elements;
        if (got[j] != expected)
          ++stats.mismatches;
        if (nm::ReadBf16(expected) != value)
          ++stats.nonzero_rounded;
      }
    }
  }
  return stats;
}

void Report(const std::string& label, const RowStats& s, std::size_t rows,
            std::size_t k) {
  Expect(s.mismatches == 0, label + ": " + std::to_string(s.mismatches) +
                                " of " + std::to_string(s.elements) +
                                " BF16 values differ from RoundBf16(oracle)");
  std::printf(
      "%-40s %4zu rows x %6zu: BF16 equal %s (%.1f%% of values "
      "changed by the rounding)\n",
      label.c_str(), rows, k, s.mismatches ? "NO" : "yes",
      s.elements ? 100.0 * double(s.nonzero_rounded) / s.elements : 0.0);
}

struct Rng {
  std::uint64_t s;
  std::uint64_t Next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
};

void PutU16(std::uint8_t* p, std::uint16_t v) {
  p[0] = static_cast<std::uint8_t>(v & 0xFF);
  p[1] = static_cast<std::uint8_t>(v >> 8);
}

// Hand-built blocks with finite binary16 scales (pattern 0 random, 1 all
// 0xFF bytes, 2 all zero bytes), as in muse_glimmer.gguf_kquant_cpu.
std::vector<std::uint8_t> RandomRows(QuantType type, std::size_t rows,
                                     std::size_t k, Rng& rng, int pattern) {
  const auto block = BlockBytes(type);
  std::vector<std::uint8_t> bytes(rows * RowBytes(type, k));
  for (auto& b : bytes)
    b = pattern == 0   ? static_cast<std::uint8_t>(rng.Next())
        : pattern == 1 ? 0xFF
                       : 0x00;
  const auto scale = [&] {
    const auto exponent = 6 + rng.Next() % 10;
    return static_cast<std::uint16_t>((exponent << 10) | (rng.Next() & 1023));
  };
  for (std::size_t at = 0; at < bytes.size(); at += block) {
    auto* p = bytes.data() + at;
    if (type == QuantType::kQ8_0) {
      PutU16(p, scale());
    } else if (type == QuantType::kQ4_K || type == QuantType::kQ5_K) {
      PutU16(p, scale());
      PutU16(p + 2, scale());
    } else if (type == QuantType::kQ6_K) {
      PutU16(p + 208, scale());
    }
  }
  return bytes;
}

void HandBuilt() {
  Rng rng{0x6A09E667F3BCC908ULL};
  for (const auto type : {QuantType::kQ8_0, QuantType::kQ4_K, QuantType::kQ5_K,
                          QuantType::kQ6_K}) {
    for (int pattern = 0; pattern < 3; ++pattern)
      for (const std::size_t k : {256, 6656}) {
        const auto rows = RandomRows(type, 8, k, rng, pattern);
        Report(std::string(QuantTypeName(type)) +
                   (pattern == 0   ? " random"
                    : pattern == 1 ? " all-ones"
                                   : " all-zero") +
                   " k=" + std::to_string(k),
               CheckRows(type, rows.data(), 8, k), 8, k);
      }
  }
  // F32 rows (the route accepts them): random bit patterns, signed zeros,
  // infinities, NaN, the largest finite value and exact BF16 ties.
  std::vector<float> values(4096);
  for (auto& v : values) {
    auto bits = static_cast<std::uint32_t>(rng.Next());
    std::memcpy(&v, &bits, 4);
  }
  const float specials[] = {0.0F,
                            -0.0F,
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::max(),
                            1.0F + 0x1p-8F,
                            1.0F + 0x3p-8F,
                            -(1.0F + 0x1p-8F),
                            0x1p-126F,
                            0x1p-149F};
  std::copy(std::begin(specials), std::end(specials), values.begin());
  Report("F32 random bits and specials",
         CheckRows(QuantType::kF32,
                   reinterpret_cast<const std::uint8_t*>(values.data()), 1,
                   values.size()),
         1, values.size());
  // Round to nearest even at the tie: 1 + 2^-8 is halfway between 1 and
  // 1 + 2^-7 and goes to 1; 1 + 3 x 2^-8 goes up to 1 + 2^-6.
  Expect(nm::ReadBf16(prefill_fast::ActivationBf16(1.0F + 0x1p-8F)) == 1.0F,
         "tie rounds to even (down)");
  Expect(nm::ReadBf16(prefill_fast::ActivationBf16(1.0F + 0x3p-8F)) ==
             1.0F + 0x1p-6F,
         "tie rounds to even (up)");
  Expect(nm::IsNanBf16(prefill_fast::ActivationBf16(
             std::numeric_limits<float>::quiet_NaN())),
         "NaN stays NaN");
  Expect(nm::ReadBf16(
             prefill_fast::ActivationBf16(std::numeric_limits<float>::max())) ==
             std::numeric_limits<float>::infinity(),
         "FP32 max rounds to infinity in BF16 (overflow is not hidden)");
}

// Every block-type (type, shape) class of a GGUF: 16 rows (or all rows) at
// the start, the middle and the end of one tensor of the class.
int Classes(const fs::path& model, bool official) {
  GgufOpenOptions open;
  open.require_official = official;
  const auto files = OpenGgufFiles(model, open);
  std::ifstream input(model, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + model.string());
  std::map<std::string, const GgufTensor*> classes;
  for (const auto& t : files.tensors) {
    if (!IsBlockType(t.type))
      continue;
    classes.emplace(std::string(QuantTypeName(t.type)) + " " +
                        std::to_string(t.cols()) + "x" +
                        std::to_string(t.rows()),
                    &t);
  }
  Expect(!classes.empty(), model.filename().string() + ": no block tensor");
  for (const auto& [key, t] : classes) {
    const std::size_t rows = t->rows();
    const std::size_t take = std::min<std::size_t>(16, rows);
    for (const std::size_t first :
         {std::size_t{0}, (rows - take) / 2, rows - take}) {
      std::vector<std::uint8_t> bytes(take * t->row_bytes());
      input.seekg(
          static_cast<std::streamoff>(t->offset + first * t->row_bytes()));
      input.read(reinterpret_cast<char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
      if (!input)
        throw std::runtime_error("short read of " + t->name);
      Report(t->name + " rows " + std::to_string(first),
             CheckRows(t->type, bytes.data(), take, t->cols()), take,
             t->cols());
    }
  }
  std::cout << model.filename().string() << ": " << classes.size()
            << " (type, shape) classes checked\n";
  return 0;
}

void SplitAndClaim() {
  // Appends shorter than the minimum are SplitAppend's.
  const auto short_chunks = plan::SplitFastAppend(7, 95, 8192, 1024, 96);
  const auto exact_chunks = plan::SplitAppend(7, 95, 8192);
  Expect(short_chunks.size() == exact_chunks.size() && short_chunks.size() == 2,
         "95 rows: the exact split");
  for (std::size_t i = 0; i < short_chunks.size(); ++i)
    Expect(!short_chunks[i].fast &&
               short_chunks[i].rows == exact_chunks[i].rows &&
               short_chunks[i].start == exact_chunks[i].start,
           "95 rows: chunk " + std::to_string(i) + " exact");
  struct Case {
    std::size_t count;
    std::vector<std::pair<std::size_t, bool>> want;  // rows, fast
  };
  const Case cases[] = {
      {96, {{96, true}}},
      {512, {{512, true}}},
      {1024, {{1024, true}}},
      {1925, {{1024, true}, {901, true}}},
      {1030, {{1024, true}, {6, false}}},
      {1100, {{1024, true}, {64, false}, {12, false}}},
      {1120, {{1024, true}, {96, true}}},
      {2048, {{1024, true}, {1024, true}}},
  };
  for (const auto& c : cases) {
    const auto chunks = plan::SplitFastAppend(100, c.count, 8192, 1024, 96);
    bool ok = chunks.size() == c.want.size();
    std::size_t begin = 0;
    for (std::size_t i = 0; ok && i < chunks.size(); ++i) {
      ok = chunks[i].rows == c.want[i].first &&
           chunks[i].fast == c.want[i].second && chunks[i].begin == begin &&
           chunks[i].start == 100 + begin;
      begin += chunks[i].rows;
    }
    Expect(ok && begin == c.count,
           "fast split of " + std::to_string(c.count) + " rows");
  }
  const auto doubled = plan::SplitFastAppend(0, 1925, 8192, 2048, 96);
  Expect(doubled.size() == 1 && doubled[0].rows == 1925 && doubled[0].fast,
         "2048-row chunks: 1925 rows in one chunk");
  const auto forced = plan::SplitFastAppend(0, 46, 8192, 1024, 16);
  Expect(forced.size() == 1 && forced[0].fast, "minimum 16: 46 rows fast");
  bool refused = false;
  try {
    (void)plan::SplitFastAppend(8000, 193, 8192, 1024, 96);
  } catch (const std::length_error&) {
    refused = true;
  }
  Expect(refused, "fast split past the context refused");
  const std::pair<std::size_t, std::size_t> bad_splits[] = {
      {1024, 0}, {64, 96}, {8192, 96}};
  for (const auto& [chunk, minimum] : bad_splits) {
    refused = false;
    try {
      (void)plan::SplitFastAppend(0, 200, 8192, chunk, minimum);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Expect(refused, "fast split with chunk " + std::to_string(chunk) +
                        ", minimum " + std::to_string(minimum) + " refused");
  }

  // The claim at the official dimensions.
  GgufTextConfig official;
  official.sliding.assign(52, false);
  const auto exact =
      plan::PlanMemory(official, 15'865'108'480ULL, 8192, false, false);
  Expect(exact.fast_prefill == 0, "exact claim has no fast part");
  Expect(plan::ChunkActivationBytes(official, plan::kChunkRows) ==
             exact.activations,
         "chunk activations at 64 rows equal the exact claim's");
  Expect(plan::DescribeMemory(exact, 8192, false).find("fast") ==
             std::string::npos,
         "exact claim line unchanged");
  const auto fast = plan::PlanFastPrefill(official, 1024);
  Expect(fast.weight_scratch == 2ULL * 19968 * 6656,
         "weight scratch = FFN matrix in BF16 (265,814,016 bytes)");
  Expect(fast.input_bf16 == 2ULL * 1024 * 19968, "chunk input in BF16");
  Expect(fast.output_bf16 == 2ULL * 1024 * 19968, "chunk output in BF16");
  Expect(fast.activations ==
             plan::ChunkActivationBytes(official, 1024) - exact.activations,
         "chunk activations beyond 64 rows");
  Expect(fast.blas_workspace == 80ULL << 20, "hipBLASLt workspace");
  auto with_fast = exact;
  with_fast.fast_prefill = fast.Total();
  Expect(with_fast.Total() == exact.Total() + fast.Total(),
         "fast part counted in the total");
  Expect(plan::DescribeMemory(with_fast, 8192, false).find("fast prefill") !=
             std::string::npos,
         "fast part printed");
  std::cout << plan::DescribeFastPrefill(fast) << "\n"
            << plan::DescribeMemory(with_fast, 8192, false) << "\n";
  const auto fast2048 = plan::PlanFastPrefill(official, 2048);
  std::printf("chunk 1024: %.3f GB; chunk 2048: %.3f GB\n", fast.Total() / 1e9,
              fast2048.Total() / 1e9);
  for (const std::size_t bad :
       {std::size_t{32}, std::size_t{1000}, std::size_t{8192}}) {
    refused = false;
    try {
      (void)plan::PlanFastPrefill(official, bad);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Expect(refused, "chunk " + std::to_string(bad) + " refused");
  }
}

void Options() {
  Expect(ParsePrefillRoute(std::nullopt) == PrefillRoute::kExact,
         "probe --prefill absent: exact");
  Expect(ParsePrefillRoute(std::string("exact")) == PrefillRoute::kExact,
         "probe --prefill exact");
  Expect(ParsePrefillRoute(std::string("fast")) == PrefillRoute::kFast,
         "probe --prefill fast");
  for (const char* bad : {"", "Fast", "bf16", "fast "}) {
    bool refused = false;
    try {
      (void)ParsePrefillRoute(std::string(bad));
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Expect(refused, std::string("probe --prefill '") + bad + "' refused");
  }
  Expect(PrefillRouteName(PrefillRoute::kFast) == "fast" &&
             PrefillRouteName(PrefillRoute::kExact) == "exact",
         "route names");
}

void Profiler() {
  // A scripted clock: every read advances one second; sync calls counted.
  double now = 0.0;
  int syncs = 0;
  GgufProfiler off(false, [&] { ++syncs; }, [&] { return now += 1.0; });
  {
    auto a = off.Time(GgufStage::kNorms);
    auto b = off.Time(GgufStage::kDequant);
  }
  Expect(syncs == 0 && off.Read().Sum() == 0.0,
         "profiling off: no wait, no time");
  GgufProfiler on(true, [&] { ++syncs; }, [&] { return now += 1.0; });
  const int after_reset = syncs;
  {
    auto product = on.Time(GgufStage::kProductFfnUp);  // +1 to other
    {
      auto dequant = on.Time(GgufStage::kDequant);  // +1 to product
    }  // +1 to dequant
  }  // +1 to product
  const auto p = on.Read();  // +1 to other
  const auto at = [&](GgufStage s) {
    return p.seconds[static_cast<std::size_t>(s)];
  };
  Expect(at(GgufStage::kProductFfnUp) == 2.0 &&
             at(GgufStage::kDequant) == 1.0 && at(GgufStage::kOther) == 2.0,
         "nested scopes charge exclusive time");
  Expect(p.scopes[static_cast<std::size_t>(GgufStage::kDequant)] == 1,
         "scope count");
  Expect(syncs - after_reset == 5, "one wait per boundary and per read");
  Expect(p.Sum() == p.wall_seconds, "stage sum equals the wall time");
  std::cout << "stage timers (scripted clock):\n" << DescribeProfile(p);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--real") {
      fs::path model;
      if (const char* file = std::getenv("GUFO_MUSE_GLIMMER_GGUF_FILE");
          file && *file) {
        model = file;
      } else if (const char* dir = std::getenv("GUFO_MUSE_GLIMMER_GGUF");
                 dir && *dir) {
        const auto found = FindMainGguf(dir);
        if (!found) {
          std::cerr << "FAIL: no muse-glimmer GGUF in GUFO_MUSE_GLIMMER_GGUF\n";
          return 1;
        }
        model = *found;
      } else {
        std::cout << "GUFO_MUSE_GLIMMER_GGUF_FILE and GUFO_MUSE_GLIMMER_GGUF "
                     "unset; skipped\n";
        return 77;
      }
      Classes(model, true);
    } else {
      if (argc < 2)
        throw std::invalid_argument("usage: prefill_fast_cpu_test TINY_DIR");
      HandBuilt();
      Classes(fs::path(argv[1]) / "tiny_q4.gguf", false);
      SplitAndClaim();
      Options();
      Profiler();
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "prefill_fast_cpu: ok\n";
  return 0;
}
