// muse_glimmer.gpu.q4_tiny (own work, MIT): the GGUF engine on the tiny
// K-quant model of package Q3 (tests/fixtures/tiny/tiny_q4.gguf, written by
// tools/reference/make_tiny_gguf.py) against that package's FP32 capture
// (tiny_q4_capture.safetensors: ids.<case> [T] I64, taps.<case> [layers][T]
// [H] F32, logits.<case> [T][V] F32, greedy.<case> [8] I64 for the cases
// "short" (12 ids) and "window" (24 ids)). Written and compiled in the code
// round; it runs only on a gfx1151 device (labels gpu, RESOURCE_LOCK
// muse_glimmer_gpu). Exit 77 when the fixture is absent.
//
// Gates:
//   K1     every tap and the logits of both cases within relative L2 1e-4 of
//          the capture, greedy ids equal; passed by the FP32 K/V run or the
//          binary16 one (both printed; the capture keeps K/V in FP32)
//   G-inv  appends of 1, 5 and 16 rows (and 24 at once) give the bits of 24
//          single-token appends: every logits row, every tap row, then 4
//          more greedy steps
//   trunc  Truncate then re-append gives the bits of a fresh run; after
//          Truncate(n) inside the last append, LastLogits is row n - 1
//   narrow (package M4) G-inv and trunc again with narrow_rows on, against
//          the single-token appends of the 0.3.0 route, with appends of 1,
//          2, 3, 4 and 8 rows added (the widths 4 and 8 and their padding)
//   host   EmbedRows equals the CPU dequantization + weightless norm within
//          1e-6; RawEmbedRows equals the CPU dequantization bitwise; EmbedRows
//          rows given back as embedding overrides give the bits of the plain
//          run; HeadArgmax matches the CPU head argmax on rows with a clear CPU
//          margin; HeadReadout agrees with a host softmax of LastLogits
//
//   gpu_q4_tiny_test <tiny fixture directory>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/gguf/hip/gguf_engine_hip.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "tests/support/capture_io.hpp"
#include "third_party/gufo-qwen-kernels/ggml_dequant.hpp"

namespace {
namespace fs = std::filesystem;
namespace nm = muse_glimmer::numerics;
using namespace muse_glimmer;
using testing::Safetensors;

constexpr double kK1 = 1e-4;
int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

double RelL2(std::span<const float> got, std::span<const float> want) {
  if (got.size() != want.size())
    return INFINITY;
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    diff += d * d;
    norm += static_cast<double>(want[i]) * want[i];
  }
  return std::sqrt(diff / norm);
}

bool SameBits(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Case {
  std::string name;
  std::vector<std::int32_t> ids;
  std::vector<std::int32_t> greedy;
};

TapRequest AllTaps(std::size_t layers) {
  TapRequest r;
  r.layer_mask = (std::uint64_t{1} << layers) - 1;
  r.rows = TapRows::kAll;
  return r;
}

GgufEngineOptions Options(bool kv_fp32) {
  GgufEngineOptions o;
  o.context = 64;
  o.kv_fp32 = kv_fp32;
  o.keep_all_rows = true;
  return o;
}

// K1 for one engine: worst relative L2 over taps and logits, greedy match.
struct K1Result {
  double worst = 0.0;
  std::string where;
  bool greedy = true;
};

K1Result K1(GgufEngine& engine, const Case& c, const Safetensors& capture) {
  const auto& t = engine.config();
  K1Result result;
  engine.Reset();
  AppendOptions options;
  options.taps = AllTaps(t.layers);
  TapOutput taps;
  engine.Append(c.ids, options, &taps);
  const auto want_taps = capture.Floats("taps." + c.name);
  const auto per_layer = c.ids.size() * t.hidden;
  for (const auto& layer : taps.layers) {
    const double e =
        RelL2(layer.values,
              std::span<const float>(want_taps.data() + layer.layer * per_layer,
                                     per_layer));
    if (!(e <= result.worst)) {
      result.worst = e;
      result.where = c.name + " tap " + std::to_string(layer.layer);
    }
  }
  const double logits =
      RelL2(engine.AllLogits(), capture.Floats("logits." + c.name));
  if (!(logits <= result.worst)) {
    result.worst = logits;
    result.where = c.name + " logits";
  }
  for (const auto want : c.greedy) {
    const auto id = nm::ArgmaxLowest(engine.LastLogits());
    result.greedy = result.greedy && id == want;
    engine.Append(std::span(&id, 1), {}, nullptr);
  }
  return result;
}

// Per-position logits and taps of `ids` appended in pieces of `sizes`
// (cycled), then `extra` greedy single-token steps.
struct Trace {
  std::vector<float> logits;  // positions x vocab
  std::vector<float> taps;    // positions x layers x hidden
  std::vector<std::int32_t> greedy;
};

Trace Run(GgufEngine& engine, const std::vector<std::int32_t>& ids,
          const std::vector<std::size_t>& sizes, std::size_t extra) {
  const auto& t = engine.config();
  Trace trace;
  engine.Reset();
  AppendOptions options;
  options.taps = AllTaps(t.layers);
  std::size_t at = 0, piece = 0;
  while (at < ids.size()) {
    const auto n = std::min(sizes[piece++ % sizes.size()], ids.size() - at);
    TapOutput taps;
    engine.Append(std::span(ids).subspan(at, n), options, &taps);
    const auto logits = engine.AllLogits();
    trace.logits.insert(trace.logits.end(), logits.begin(), logits.end());
    for (std::size_t r = 0; r < n; ++r)
      for (const auto& layer : taps.layers)
        trace.taps.insert(
            trace.taps.end(),
            layer.values.begin() + static_cast<long>(r * t.hidden),
            layer.values.begin() + static_cast<long>((r + 1) * t.hidden));
    at += n;
  }
  for (std::size_t i = 0; i < extra; ++i) {
    const auto id = nm::ArgmaxLowest(engine.LastLogits());
    trace.greedy.push_back(id);
    engine.Append(std::span(&id, 1), {}, nullptr);
  }
  const auto last = engine.LastLogits();
  trace.logits.insert(trace.logits.end(), last.begin(), last.end());
  return trace;
}

// `narrow`: the reference stays the 0.3.0 route (narrow_rows off); the other
// runs take the narrow widths (M4), with more append sizes.
void GInv(GgufEngine& engine, const Case& c, bool narrow = false) {
  engine.SetNarrowRows(false);
  const auto single = Run(engine, c.ids, {1}, 4);
  engine.SetNarrowRows(narrow);
  struct Mode {
    const char* label;
    std::vector<std::size_t> sizes;
  };
  std::vector<Mode> modes = {{"appends of 5", {5}},
                             {"appends of 16", {16}},
                             {"one append", {c.ids.size()}},
                             {"1, 16, 5, 2", {1, 16, 5, 2}}};
  if (narrow)
    modes.insert(modes.end(), {{"appends of 1", {1}},
                               {"appends of 2", {2}},
                               {"appends of 3", {3}},
                               {"appends of 4", {4}},
                               {"appends of 8", {8}},
                               {"8, 3, 1, 4", {8, 3, 1, 4}}});
  const char* route = narrow ? "narrow " : "";
  for (const auto& mode : modes) {
    const auto other = Run(engine, c.ids, mode.sizes, 4);
    const bool same = SameBits(single.logits, other.logits) &&
                      SameBits(single.taps, other.taps) &&
                      single.greedy == other.greedy;
    Expect(same, std::string("G-inv: ") + route + mode.label +
                     " differ from single-token appends");
    std::printf("G-inv %s%-14s: %s\n", route, mode.label,
                same ? "bit-identical" : "DIFFERENT");
  }
  engine.SetNarrowRows(false);
}

void Truncation(GgufEngine& engine, const Case& c) {
  const auto& t = engine.config();
  const auto fresh = Run(engine, c.ids, {c.ids.size()}, 0);
  // Truncate inside the last append: LastLogits is that row.
  engine.Reset();
  engine.Append(c.ids, {}, nullptr);
  engine.Truncate(20);
  const auto kept = engine.LastLogits();
  Expect(SameBits(kept, std::span<const float>(
                            fresh.logits.data() + 19 * t.vocab, t.vocab)),
         "LastLogits after Truncate(20) is not row 19");
  // Truncate then re-append the dropped ids.
  engine.Truncate(10);
  engine.Append(std::span(c.ids).subspan(10), {}, nullptr);
  const auto again = engine.AllLogits();
  Expect(
      SameBits(again, std::span<const float>(fresh.logits.data() + 10 * t.vocab,
                                             (c.ids.size() - 10) * t.vocab)),
      "Truncate(10) + re-append differs from a fresh run");
  // Deeper: back to 3, different ids, then the original ids again.
  engine.Truncate(3);
  std::vector<std::int32_t> other(c.ids.begin() + 3, c.ids.end());
  std::reverse(other.begin(), other.end());
  engine.Append(other, {}, nullptr);
  engine.Truncate(3);
  engine.Append(std::span(c.ids).subspan(3), {}, nullptr);
  Expect(SameBits(
             engine.LastLogits(),
             std::span<const float>(
                 fresh.logits.data() + (c.ids.size() - 1) * t.vocab, t.vocab)),
         "overwritten positions leak into the re-appended run");
  bool threw = false;
  try {
    engine.Truncate(5);
    (void)engine.AllLogits();
  } catch (const std::logic_error&) {
    threw = true;
  }
  Expect(threw, "AllLogits after Truncate must throw");
  std::printf("truncate: checked\n");
}

std::vector<float> DequantizeRow(QuantType type, const std::uint8_t* row,
                                 std::size_t k) {
  std::vector<float> out(k);
  switch (type) {
    case QuantType::kQ4_K:
      gufo_quant::DequantizeQ4_K(row, out.data(), k);
      break;
    case QuantType::kQ5_K:
      gufo_quant::DequantizeQ5_K(row, out.data(), k);
      break;
    case QuantType::kQ6_K:
      gufo_quant::DequantizeQ6_K(row, out.data(), k);
      break;
    case QuantType::kQ8_0:
      gufo_quant::DequantizeQ8_0(row, out.data(), k);
      break;
    default:
      throw std::invalid_argument("not a block type");
  }
  return out;
}

void Host(GgufEngine& engine, const GgufFiles& files,
          const std::vector<std::uint8_t>& image, const Case& c) {
  const auto& t = engine.config();
  const auto& embd = files.Find(GgufRole::kTokenEmbd);
  const auto& head = files.Find(GgufRole::kOutput);
  // EmbedRows against the CPU.
  const auto rows = engine.EmbedRows(c.ids);
  std::vector<float> want(rows.size());
  for (std::size_t r = 0; r < c.ids.size(); ++r) {
    const auto w = DequantizeRow(
        embd.type, image.data() + embd.offset + c.ids[r] * embd.row_bytes(),
        t.hidden);
    double sum = 0.0;
    for (const auto v : w)
      sum += static_cast<double>(v) * v;
    const double s = 1.0 / std::sqrt(sum / t.hidden + t.rms_eps);
    for (std::size_t i = 0; i < t.hidden; ++i)
      want[r * t.hidden + i] = static_cast<float>(w[i] * s);
  }
  const double embed_error = RelL2(rows, want);
  Expect(embed_error <= 1e-6,
         "EmbedRows relative L2 " + std::to_string(embed_error));
  // RawEmbedRows is the stored row decoded, bit for bit (exact decode).
  const auto raw = engine.RawEmbedRows(c.ids);
  std::vector<float> raw_want;
  for (const auto id : c.ids) {
    const auto w = DequantizeRow(
        embd.type, image.data() + embd.offset + id * embd.row_bytes(),
        t.hidden);
    raw_want.insert(raw_want.end(), w.begin(), w.end());
  }
  Expect(SameBits(raw, raw_want), "RawEmbedRows differs from the CPU decode");
  // The rows given back as overrides reproduce the plain run.
  engine.Reset();
  engine.Append(c.ids, {}, nullptr);
  const auto plain = engine.AllLogits();
  std::vector<EmbeddingOverride> overrides;
  for (std::size_t r = 0; r < c.ids.size(); r += 3)
    overrides.push_back(
        {r, std::span<const float>(rows.data() + r * t.hidden, t.hidden)});
  AppendOptions options;
  options.overrides = overrides;
  engine.Reset();
  engine.Append(c.ids, options, nullptr);
  Expect(SameBits(engine.AllLogits(), plain),
         "EmbedRows rows as overrides change the logits");
  // HeadArgmax against the CPU head on the same rows.
  const auto ids = engine.HeadArgmax(rows, c.ids.size());
  std::size_t clear = 0, agree = 0;
  std::vector<std::vector<float>> head_rows(head.rows());
  for (std::size_t v = 0; v < head.rows(); ++v)
    head_rows[v] = DequantizeRow(
        head.type, image.data() + head.offset + v * head.row_bytes(), t.hidden);
  for (std::size_t r = 0; r < c.ids.size(); ++r) {
    double best = -INFINITY, second = -INFINITY;
    std::int32_t arg = -1;
    for (std::size_t v = 0; v < head.rows(); ++v) {
      double z = 0.0;
      for (std::size_t i = 0; i < t.hidden; ++i)
        z += static_cast<double>(head_rows[v][i]) * rows[r * t.hidden + i];
      if (z > best) {
        second = best;
        best = z;
        arg = static_cast<std::int32_t>(v);
      } else if (z > second) {
        second = z;
      }
    }
    if (best - second > 1e-3 * std::max(1.0, std::fabs(best))) {
      ++clear;
      agree += ids[r] == arg;
    }
  }
  Expect(clear > 0 && agree == clear,
         "HeadArgmax agrees on " + std::to_string(agree) + " of " +
             std::to_string(clear) + " clear rows");
  // HeadReadout of the final residual row against a host softmax of
  // LastLogits.
  engine.Reset();
  AppendOptions tap_last;
  tap_last.taps.layer_mask = std::uint64_t{1} << (t.layers - 1);
  TapOutput taps;
  engine.Append(c.ids, tap_last, &taps);
  const auto logits = engine.LastLogits();
  const auto top = engine.HeadReadout(taps.layers.at(0).values, 1, 5).at(0);
  double z = 0.0;
  const float peak = *std::max_element(logits.begin(), logits.end());
  for (const auto v : logits)
    z += std::exp(static_cast<double>(v) - peak);
  bool readout = top.size() == 5;
  for (const auto& entry : top) {
    const double p = std::exp(static_cast<double>(logits[entry.id]) - peak) / z;
    readout = readout && std::fabs(p - entry.probability) <= 1e-6;
  }
  readout = readout && top[0].id == nm::ArgmaxLowest(logits);
  Expect(readout, "HeadReadout disagrees with the host softmax");
  std::printf(
      "host: EmbedRows %.2e, HeadArgmax %zu/%zu clear rows, "
      "HeadReadout %s\n",
      embed_error, agree, clear, readout ? "ok" : "DIFFERENT");
}

int Main(int argc, char** argv) {
  if (argc != 2)
    throw std::invalid_argument("usage: gpu_q4_tiny_test <tiny fixture dir>");
  const fs::path dir = argv[1];
  const auto gguf = dir / "tiny_q4.gguf";
  const auto capture_path = dir / "tiny_q4_capture.safetensors";
  if (!fs::exists(gguf) || !fs::exists(capture_path)) {
    std::cout << "the tiny K-quant fixture (package Q3) is absent; skipped\n";
    return 77;
  }
  GgufOpenOptions open;
  open.require_official = false;
  const auto files = OpenGgufFiles(gguf, open);
  std::ifstream input(gguf, std::ios::binary);
  const std::vector<std::uint8_t> image(std::istreambuf_iterator<char>(input),
                                        {});
  const Safetensors capture(capture_path);
  std::vector<Case> cases;
  for (const char* name : {"short", "window"})
    cases.push_back({name, capture.Ints(std::string("ids.") + name),
                     capture.Ints(std::string("greedy.") + name)});
  Expect(cases[1].ids.size() > files.config.window,
         "the window case is longer than the window");

  auto fp32 = GgufEngine::Open(files, Options(true));
  auto f16 = GgufEngine::Open(files, Options(false));
  bool k1_any = false;
  for (auto* engine : {fp32.get(), f16.get()}) {
    double worst = 0.0;
    std::string where;
    bool greedy = true;
    for (const auto& c : cases) {
      const auto r = K1(*engine, c, capture);
      if (!(r.worst <= worst)) {
        worst = r.worst;
        where = r.where;
      }
      greedy = greedy && r.greedy;
    }
    const bool pass = worst <= kK1 && greedy;
    k1_any = k1_any || pass;
    std::printf("K1 %s K/V: worst relative L2 %.3e (%s), greedy %s -> %s\n",
                engine->options().kv_fp32 ? "FP32    " : "binary16", worst,
                where.c_str(), greedy ? "equal" : "DIFFERENT",
                pass ? "pass" : "fail");
  }
  Expect(k1_any, "K1: neither K/V precision meets 1e-4 with equal greedy ids");
  for (auto* engine : {f16.get(), fp32.get()}) {
    GInv(*engine, cases[1]);
    Truncation(*engine, cases[1]);
  }
  Host(*f16, files, image, cases[1]);
  // M4 (verify): the same gates on the narrow route.
  for (auto* engine : {f16.get(), fp32.get()}) {
    GInv(*engine, cases[1], true);
    engine->SetNarrowRows(true);
    Truncation(*engine, cases[1]);
    engine->SetNarrowRows(false);
  }
  f16->SetNarrowRows(true);
  Host(*f16, files, image, cases[1]);
  f16->SetNarrowRows(false);
  if (failures) {
    std::cout << "muse_glimmer.gpu.q4_tiny: " << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "muse_glimmer.gpu.q4_tiny: pass\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Main(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.gpu.q4_tiny: " << error.what() << "\n";
    return 1;
  }
}
