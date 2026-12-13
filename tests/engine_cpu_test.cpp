// CPU checks of the HIP engine's device-independent parts (own work, MIT):
//   engine_cpu_test plan <fixtures>      upload plan of the real checkpoint
//       (sparse copies of the real shard headers), single-file plans,
//       memory table, key ranges, chunking, cache arithmetic
//   engine_cpu_test numerics <fixtures>  the BF16 rounding points against
//       CPU torch tables (tests/fixtures/engine_tables.safetensors) and, when
//       present, the tiny bf16 capture's logits against the softcap
// No HIP header is included and no device is opened.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/hip/kv_layout.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "muse_glimmer/hip/upload_plan.hpp"
#include "muse_glimmer/model_files.hpp"
#include "tests/support/capture_io.hpp"

namespace {
namespace fs = std::filesystem;
namespace kv = muse_glimmer::kv;
namespace nm = muse_glimmer::numerics;
using muse_glimmer::Role;
using muse_glimmer::testing::Safetensors;
using muse_glimmer::testing::SafetensorsWriter;

constexpr std::uint64_t kShard1Size = 49950112952ULL;
constexpr std::uint64_t kShard2Size = 9603322320ULL;
// 52 x 967,888,896 + 2 x 2,689,662,976 + 13,312 (arithmetic from the shapes).
constexpr std::uint64_t kTextBytes = 55709561856ULL;

int failures = 0;
void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    ++failures;
  }
}
void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}
template<typename Callable>
bool Refuses(Callable&& call) {
  try {
    call();
    return false;
  } catch (const std::invalid_argument&) {
    return true;
  } catch (const std::length_error&) {
    return true;
  } catch (const std::runtime_error&) {
    return true;
  }
}

std::string Slurp(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  return {std::istreambuf_iterator<char>(input), {}};
}

struct TemporaryDirectory {
  fs::path path =
      fs::temp_directory_path() /
      ("muse-glimmer-engine-plan-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  TemporaryDirectory() {
    if (!fs::create_directory(path))
      throw std::runtime_error("cannot create fixture directory");
  }
  ~TemporaryDirectory() {
    std::error_code ignore;
    fs::remove_all(path, ignore);
  }
};

bool WriteSparseShard(const fs::path& path, const fs::path& header_file,
                      std::uint64_t size) {
  const auto header = Slurp(header_file);
  {
    std::ofstream output(path, std::ios::binary);
    std::array<char, 8> length{};
    for (std::size_t i = 0; i < 8; ++i)
      length[i] =
          static_cast<char>((std::uint64_t(header.size()) >> (8 * i)) & 255U);
    output.write(length.data(), 8);
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!output)
      return false;
  }
  std::error_code error;
  fs::resize_file(path, size, error);
  return !error;
}

// ---- plan -----------------------------------------------------------------

void RealPlan(const fs::path& fixtures) {
  TemporaryDirectory directory;
  for (const char* name : {"config.json", "generation_config.json",
                           "model.safetensors.index.json"})
    fs::copy_file(fixtures / name, directory.path / name);
  const bool wrote =
      WriteSparseShard(directory.path / "model-00001-of-00002.safetensors",
                       fixtures / "shard-headers/model-00001-of-00002.header.json",
                       kShard1Size) &&
      WriteSparseShard(directory.path / "model-00002-of-00002.safetensors",
                       fixtures / "shard-headers/model-00002-of-00002.header.json",
                       kShard2Size);
  Require(wrote, "sparse shard fixture could not be written here");
  muse_glimmer::ModelFiles files(directory.path);
  const auto plan = muse_glimmer::PlanTextUpload(files);
  const auto& t = plan.text;
  Expect(plan.items.size() == 627, "real plan has 627 text tensors");
  Expect(!plan.head_tied, "real head is untied");
  Expect(plan.weight_bytes == kTextBytes,
         "real text bytes " + std::to_string(plan.weight_bytes));
  Expect(plan.shards.size() == 2 && plan.shard_sizes[0] == kShard1Size &&
             plan.shard_sizes[1] == kShard2Size,
         "shard sizes");
  Expect(plan.items.front().role == Role::kEmbedTokens &&
             plan.items[1].role == Role::kInputNorm &&
             plan.items[1].layer == 0 &&
             plan.items[12].role == Role::kPostFfNorm &&
             plan.items[625].role == Role::kFinalNorm &&
             plan.items.back().role == Role::kLmHead,
         "upload order");
  std::set<std::string> names;
  std::uint64_t bytes = 0;
  for (std::size_t i = 0; i < plan.items.size(); ++i) {
    const auto& item = plan.items[i];
    Expect(names.insert(item.name).second, "duplicate " + item.name);
    Expect(!muse_glimmer::IsVision(item.role), "vision tensor " + item.name);
    const auto& location = files.Find(item.name);
    Expect(location.offset == item.offset && location.bytes == item.bytes &&
               location.shard == item.shard && location.shape == item.shape,
           "plan disagrees with discovery for " + item.name);
    Expect(item.shape == muse_glimmer::TextShape(t, item.role),
           "shape of " + item.name);
    Expect(item.offset + item.bytes <= plan.shard_sizes[item.shard],
           "extent of " + item.name);
    bytes += item.bytes;
    if (i >= 1 && i < 1 + 52 * muse_glimmer::kTensorsPerLayer) {
      const auto j = i - 1;
      Expect(item.layer == int(j / muse_glimmer::kTensorsPerLayer) &&
                 item.role == muse_glimmer::kLayerRoles
                                  [j % muse_glimmer::kTensorsPerLayer],
             "layer order at " + std::to_string(i));
    }
  }
  Expect(bytes == plan.weight_bytes, "weight byte sum");
  // Independent sum over the real headers: every non-vision tensor.
  std::uint64_t header_bytes = 0;
  for (int shard = 1; shard <= 2; ++shard) {
    const auto text =
        Slurp(fixtures / ("shard-headers/model-0000" + std::to_string(shard) +
                          "-of-00002.header.json"));
    const auto header = muse_glimmer::ParseShardHeader(
        std::as_bytes(std::span(text.data(), text.size())),
        shard == 1 ? kShard1Size : kShard2Size);
    for (const auto& tensor : header.header.tensors)
      if (tensor.name.find("vision") == std::string::npos)
        header_bytes += tensor.end - tensor.begin;
  }
  Expect(header_bytes == plan.weight_bytes,
         "text bytes from the headers " + std::to_string(header_bytes));
  Expect(plan.Find(Role::kQProj, 51).shape ==
             std::vector<std::uint64_t>{4096, 6656},
         "Find q_proj 51");

  // Memory table at the default and maximum context.
  const auto chunk = kv::PrefillChunkRows(8192, t.heads);
  Expect(chunk == 512, "chunk rows at 8192: " + std::to_string(chunk));
  const auto m = muse_glimmer::PlanDeviceMemory(t, plan.weight_bytes, 8192,
                                                chunk, false);
  std::cout << muse_glimmer::DescribeMemory(m);
  Expect(m.kv_cache == 436207616ULL, "kv bytes at 8192");
  Expect(m.scores == 268435456ULL, "score bytes at 8192");
  Expect(m.repeated_values == 67108864ULL, "repeated value bytes at 8192");
  Expect(m.total() > 56'000'000'000ULL && m.total() < 57'500'000'000ULL,
         "total near 57 GB at 8192: " + std::to_string(m.total()));
  const auto chunk_max = kv::PrefillChunkRows(32768, t.heads);
  Expect(chunk_max == 128, "chunk rows at 32768");
  const auto mx = muse_glimmer::PlanDeviceMemory(t, plan.weight_bytes, 32768,
                                                 chunk_max, true);
  std::cout << muse_glimmer::DescribeMemory(mx);
  Expect(mx.kv_cache == 1744830464ULL, "kv bytes at 32768");
  Expect(mx.scores == 268435456ULL, "score bytes stay at the budget");
  Expect(mx.total() < 60'000'000'000ULL, "total at 32768 below 60 GB");
  Expect(Refuses([&] {
           (void)muse_glimmer::PlanDeviceMemory(t, 1, 0, 1, false);
         }),
         "context 0 accepted");
  Expect(Refuses([&] {
           (void)muse_glimmer::PlanDeviceMemory(t, 1, 32769, 1, false);
         }),
         "context 32769 accepted");
}

muse_glimmer::TextConfig TinyText() {
  muse_glimmer::TextConfig t;
  t.layers = 8;
  t.hidden = 48;
  t.heads = 4;
  t.kv_heads = 2;
  t.head_dim = 8;
  t.mlp = 96;
  t.vocab = 256;
  t.window = 8;
  t.kinds.clear();
  t.layer_rope_theta.clear();
  for (std::size_t i = 0; i < t.layers; ++i) {
    const bool full = i % 4 == 3;
    t.kinds.push_back(full ? muse_glimmer::LayerKind::kFull
                           : muse_glimmer::LayerKind::kSliding);
    t.layer_rope_theta.push_back(full ? 0.0 : t.rope_theta);
  }
  return t;
}

void WriteSynthetic(const fs::path& path, const muse_glimmer::TextConfig& t,
                    bool head, Role bad_role = Role::kVisPatchEmbed,
                    bool bad_dtype = false) {
  SafetensorsWriter writer;
  const auto add = [&](Role role, int layer) {
    auto shape = muse_glimmer::TextShape(t, role);
    if (role == bad_role)
      shape.back() += 1;
    std::uint64_t n = 1;
    for (const auto d : shape)
      n *= d;
    writer.Words(muse_glimmer::TensorName(role, layer),
                 bad_dtype && role == Role::kFinalNorm ? "F16" : "BF16", shape,
                 std::vector<std::uint16_t>(n, 0x3f80));
  };
  add(Role::kEmbedTokens, -1);
  for (std::size_t l = 0; l < t.layers; ++l)
    for (const auto role : muse_glimmer::kLayerRoles)
      add(role, int(l));
  add(Role::kFinalNorm, -1);
  if (head)
    add(Role::kLmHead, -1);
  writer.Words("model.vision_tower.ln_pre.weight", "BF16", {4},
               std::vector<std::uint16_t>(4, 0));
  writer.Write(path);
}

void FilePlans() {
  TemporaryDirectory directory;
  const auto t = TinyText();
  const auto good = directory.path / "good.safetensors";
  WriteSynthetic(good, t, true);
  const auto plan = muse_glimmer::PlanTextUpload(good, t, false);
  Expect(plan.items.size() == 2 + 8 * 12 + 1, "tiny plan items");
  Expect(!plan.head_tied, "tiny plan with head");
  Safetensors file(good);
  for (const auto& item : plan.items) {
    const auto words = file.Words(item.name);
    Expect(item.bytes == words.size() * 2, "tiny bytes of " + item.name);
  }
  const auto tied = directory.path / "tied.safetensors";
  WriteSynthetic(tied, t, false);
  Expect(Refuses([&] { (void)muse_glimmer::PlanTextUpload(tied, t, false); }),
         "missing head accepted without tying");
  const auto tied_plan = muse_glimmer::PlanTextUpload(tied, t, true);
  Expect(tied_plan.head_tied && tied_plan.items.size() == 2 + 8 * 12,
         "tied plan");
  Expect(&tied_plan.Find(Role::kLmHead) == &tied_plan.Find(Role::kEmbedTokens),
         "tied head resolves to the embedding");
  const auto bad = directory.path / "bad.safetensors";
  WriteSynthetic(bad, t, true, Role::kOProj);
  Expect(Refuses([&] { (void)muse_glimmer::PlanTextUpload(bad, t, false); }),
         "wrong o_proj shape accepted");
  WriteSynthetic(bad, t, true, Role::kVisPatchEmbed, true);
  Expect(Refuses([&] { (void)muse_glimmer::PlanTextUpload(bad, t, false); }),
         "F16 final norm accepted");
  auto broken = t;
  broken.kinds.pop_back();
  Expect(Refuses([&] { (void)muse_glimmer::PlanTextUpload(good, broken, false); }),
         "inconsistent layer kinds accepted");
}

// The visibility rule written independently, in signed arithmetic.
bool Visible(long long q, long long k, long long window) {
  return k <= q && (window == 0 || k > q - window);
}

void KeyRanges() {
  for (const std::size_t window : {0UL, 1UL, 2UL, 3UL, 8UL, 2048UL}) {
    for (std::size_t q = 0; q < 2600; q += (q < 64 ? 1 : 37)) {
      const auto span = kv::QueryKeys(q, window);
      for (std::size_t k = 0; k < q + 3; ++k) {
        const bool visible = Visible((long long)q, (long long)k,
                                     (long long)window);
        Expect(visible == !kv::Masked(q, k, window),
               "mask q=" + std::to_string(q) + " k=" + std::to_string(k) +
                   " w=" + std::to_string(window));
        Expect(visible == (k >= span.lo && k < span.hi),
               "span q=" + std::to_string(q) + " w=" + std::to_string(window));
      }
    }
    for (std::size_t start : {0UL, 1UL, 5UL, 2047UL, 2048UL, 4000UL})
      for (std::size_t rows : {1UL, 2UL, 7UL, 512UL}) {
        const auto chunk = kv::ChunkKeys(start, rows, window);
        Expect(chunk.hi == start + rows, "chunk hi");
        std::size_t lo = start + rows;
        for (std::size_t r = 0; r < rows; ++r)
          lo = std::min(lo, kv::QueryKeys(start + r, window).lo);
        Expect(chunk.lo == lo, "chunk lo start=" + std::to_string(start) +
                                   " rows=" + std::to_string(rows) +
                                   " w=" + std::to_string(window));
        // Every key in the chunk span is visible to at least one row.
        for (std::size_t k = chunk.lo; k < chunk.hi; ++k) {
          bool any = false;
          for (std::size_t r = 0; r < rows && !any; ++r)
            any = !kv::Masked(start + r, k, window);
          Expect(any, "dead key in chunk span");
        }
      }
  }
  // The sliding span of a decode step at 4096 covers exactly the window.
  Expect(kv::QueryKeys(4095, 2048).size() == 2048, "decode window keys");
  Expect(kv::QueryKeys(10, 2048).size() == 11, "decode keys before the window");
}

void Chunking() {
  Expect(kv::PrefillChunkRows(8192, 32) == 512, "chunk 8192");
  Expect(kv::PrefillChunkRows(32768, 32) == 128, "chunk 32768");
  Expect(kv::PrefillChunkRows(16384, 32) == 256, "chunk 16384");
  Expect(kv::PrefillChunkRows(1, 32) == 1, "chunk 1");
  Expect(kv::PrefillChunkRows(64, 4) == 64, "chunk capped by context");
  Expect(kv::PrefillChunkRows(8192, 32, 7) == 7, "requested chunk");
  Expect(Refuses([] { (void)kv::PrefillChunkRows(0, 32); }), "context 0");
  for (std::size_t count : {1UL, 5UL, 512UL, 513UL, 1500UL}) {
    const auto chunks = kv::SplitAppend(100, count, 512);
    std::size_t next = 0;
    for (const auto& c : chunks) {
      Expect(c.begin == next && c.rows >= 1 && c.rows <= 512 &&
                 c.start == 100 + c.begin,
             "split " + std::to_string(count));
      next += c.rows;
    }
    Expect(next == count, "split covers " + std::to_string(count));
  }
  Expect(Refuses([] { kv::CheckAppend(0, 0, 8); }), "empty append");
  Expect(Refuses([] { kv::CheckAppend(5, 4, 8); }), "overflowing append");
  Expect(!Refuses([] { kv::CheckAppend(5, 3, 8); }), "exact fit refused");
  try {
    kv::CheckAppend(8, 1, 8);
    Expect(false, "full cache accepted");
  } catch (const std::length_error&) {
  }
  Expect(kv::RowOffset(3, 256) == 768, "row offset");
  Expect(kv::CacheBytes(52, 256, 8192) == 436207616ULL, "cache bytes");
  Expect(kv::CacheBytes(8, 16, 64) == 8ULL * 2 * 16 * 2 * 64, "tiny cache");
}

int Plan(const fs::path& fixtures) {
  RealPlan(fixtures);
  FilePlans();
  KeyRanges();
  Chunking();
  if (failures)
    return 1;
  std::cout << "muse_glimmer.engine_plan ok\n";
  return 0;
}

// ---- numerics ---------------------------------------------------------------

float Next(float v, float direction) {
  return std::nextafter(v, direction);
}

// Compares f(bits) with the torch table; a mismatch counts as explained when
// `alternate(bits, ulp)` with the transcendental moved by one FP32 ulp
// matches. Returns {exact, explained, unexplained}.
struct Tally {
  std::size_t exact = 0, explained = 0, unexplained = 0;
};
Tally Compare(const std::vector<std::uint16_t>& table,
              const std::function<nm::Bf16(nm::Bf16)>& f,
              const std::function<nm::Bf16(nm::Bf16, float)>& alternate,
              const std::string& name) {
  Tally tally;
  for (std::uint32_t i = 0; i < 65536; ++i) {
    const auto x = static_cast<nm::Bf16>(i);
    if (nm::IsNanBf16(x))
      continue;
    const auto want = table[i];
    const auto got = f(x);
    if (got == want || (nm::IsNanBf16(got) && nm::IsNanBf16(want))) {
      ++tally.exact;
      continue;
    }
    if (alternate(x, INFINITY) == want || alternate(x, -INFINITY) == want) {
      ++tally.explained;
    } else {
      if (tally.unexplained < 5)
        std::cerr << name << " input 0x" << std::hex << i << " got 0x" << got
                  << " want 0x" << want << std::dec << "\n";
      ++tally.unexplained;
    }
  }
  std::cout << name << ": " << tally.exact << " exact, " << tally.explained
            << " explained by a one-ulp libm difference, "
            << tally.unexplained << " unexplained\n";
  return tally;
}

int Numerics(const fs::path& fixtures) {
  const auto path = fixtures / "engine_tables.safetensors";
  if (!fs::exists(path)) {
    std::cerr << "missing " << path << "\n";
    return 1;
  }
  Safetensors tables(path);
  muse_glimmer::TextConfig t;  // the released values
  const auto m = static_cast<float>(t.output_multiplier);
  const auto cap = static_cast<float>(t.softcap);

  const auto softcap = Compare(
      tables.Words("softcap"),
      [&](nm::Bf16 x) { return nm::SoftcapBf16(x, m, cap); },
      [&](nm::Bf16 x, float dir) {
        const float arg = nm::SoftcapTanhArgument(x, m, cap);
        return nm::SoftcapFromTanh(Next(tanhf(arg), dir), cap);
      },
      "softcap");
  const auto silu = Compare(
      tables.Words("silu"), [](nm::Bf16 x) { return nm::SiluBf16(x); },
      [](nm::Bf16 x, float dir) {
        const float v = nm::ReadBf16(x);
        return nm::SiluFromExp(v, Next(expf(-v), dir));
      },
      "silu");
  const auto sigmoid = Compare(
      tables.Words("sigmoid"), [](nm::Bf16 x) { return nm::SigmoidBf16(x); },
      [](nm::Bf16 x, float dir) {
        return nm::SigmoidFromExp(Next(expf(-nm::ReadBf16(x)), dir));
      },
      "sigmoid");
  for (const auto* tally : {&softcap, &silu, &sigmoid})
    Expect(tally->unexplained == 0 && tally->explained <= 64,
           "elementwise table mismatch beyond one-ulp libm differences");

  // RoPE: frequencies exactly; cos/sin up to a one-ulp libm difference.
  const auto positions = tables.Ints("rope.positions");
  for (const std::size_t dim : {128UL, 8UL}) {
    const auto want = tables.Floats("rope.inv_freq." + std::to_string(dim));
    const auto got = nm::RopeInverseFrequencies(dim, t.rope_theta);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
      differ += got[i] != want[i];
    std::cout << "rope.inv_freq." << dim << ": " << differ << " of "
              << got.size() << " differ\n";
    Expect(differ == 0, "RoPE inverse frequencies differ from torch");
    const auto cos_want = tables.Words("rope.cos." + std::to_string(dim));
    const auto sin_want = tables.Words("rope.sin." + std::to_string(dim));
    std::size_t exact = 0, explained = 0, unexplained = 0;
    for (std::size_t p = 0; p < positions.size(); ++p)
      for (std::size_t i = 0; i < dim / 2; ++i) {
        const float angle = static_cast<float>(positions[p]) * got[i];
        for (int which = 0; which < 2; ++which) {
          const float value = which ? std::sin(angle) : std::cos(angle);
          const auto want_bits = (which ? sin_want : cos_want)[p * dim / 2 + i];
          if (nm::RoundBf16(value) == want_bits)
            ++exact;
          else if (nm::RoundBf16(Next(value, INFINITY)) == want_bits ||
                   nm::RoundBf16(Next(value, -INFINITY)) == want_bits)
            ++explained;
          else
            ++unexplained;
        }
      }
    // The table function itself reproduces the same values at those rows.
    std::vector<nm::Bf16> cosines, sines;
    nm::RopeTables(got, positions.back() + 1, cosines, sines);
    std::size_t table_differ = 0;
    for (std::size_t p = 0; p < positions.size(); ++p)
      for (std::size_t i = 0; i < dim / 2; ++i) {
        const auto row = std::size_t(positions[p]) * (dim / 2) + i;
        table_differ += cosines[row] != cos_want[p * dim / 2 + i];
        table_differ += sines[row] != sin_want[p * dim / 2 + i];
      }
    std::cout << "rope.cos/sin." << dim << ": " << exact << " exact, "
              << explained << " explained, " << unexplained
              << " unexplained; table rows differing " << table_differ
              << "\n";
    Expect(unexplained == 0, "RoPE cos/sin beyond a one-ulp difference");
    Expect(table_differ == explained, "RopeTables disagrees with the check");
  }

  // FP32 -> BF16.
  const auto inputs = tables.Floats("round.input");
  const auto rounded = tables.Words("round.output");
  std::size_t round_differ = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto got = nm::RoundBf16(inputs[i]);
    if (got != rounded[i] && !(nm::IsNanBf16(got) && nm::IsNanBf16(rounded[i])))
      ++round_differ;
  }
  std::cout << "round: " << round_differ << " of " << inputs.size()
            << " differ\n";
  Expect(round_differ == 0, "BF16 rounding differs from torch");

  // 1 / sqrt(x) with correctly rounded steps, as the device norms compute it.
  const auto positive = tables.Floats("rsqrt.input");
  const auto rsqrt = tables.Floats("rsqrt.output");
  const auto pow_half = tables.Floats("pow_half.output");
  std::size_t rsqrt_differ = 0, pow_differ = 0;
  for (std::size_t i = 0; i < positive.size(); ++i) {
    const float mine = 1.F / std::sqrt(positive[i]);
    rsqrt_differ += mine != rsqrt[i];
    pow_differ += mine != pow_half[i];
  }
  std::cout << "rsqrt: " << rsqrt_differ << ", pow(-0.5): " << pow_differ
            << " of " << positive.size() << " differ from 1/sqrt\n";
  Expect(rsqrt_differ == 0 && pow_differ == 0,
         "torch rsqrt or pow(-0.5) is not 1/sqrt on this host");

  // The tiny bf16 capture's logits must be outputs of the BF16 softcap.
  const auto capture = fixtures / "tiny" / "capture_bf16.safetensors";
  if (fs::exists(capture)) {
    std::set<std::uint32_t> image;
    for (std::uint32_t i = 0; i < 65536; ++i)
      if (!nm::IsNanBf16(static_cast<nm::Bf16>(i)))
        image.insert(nm::SoftcapBf16(static_cast<nm::Bf16>(i), m, cap));
    Safetensors bf16(capture);
    std::size_t values = 0, outside = 0;
    for (const auto& name : bf16.Names("logits.")) {
      for (const float v : bf16.Floats(name)) {
        ++values;
        const auto bits = nm::RoundBf16(v);
        if (nm::ReadBf16(bits) != v || !image.contains(bits))
          ++outside;
      }
    }
    std::cout << "tiny bf16 capture: " << values << " logits, " << outside
              << " outside the softcap's BF16 image\n";
    Expect(values > 0 && outside == 0,
           "tiny bf16 logits are not BF16 softcap outputs");
  } else {
    std::cout << "tiny bf16 capture absent (" << capture.filename()
              << "); image check not run\n";
  }
  if (failures)
    return 1;
  std::cout << "muse_glimmer.engine_numerics ok\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3)
      throw std::invalid_argument(
          "usage: muse_glimmer_engine_cpu_test plan|numerics <fixtures>");
    const std::string mode = argv[1];
    if (mode == "plan")
      return Plan(argv[2]);
    if (mode == "numerics")
      return Numerics(argv[2]);
    throw std::invalid_argument("unknown mode " + mode);
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer engine cpu test: " << error.what() << "\n";
    return 1;
  }
}
