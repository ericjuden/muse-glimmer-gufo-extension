// muse_glimmer.gpu.q4_prefill (own work, MIT): the fast prefill route
// (GgufEngineOptions::prefill = kFast, provider option --muse-prefill fast)
// against the exact route and the llama.cpp capture, on the real GGUF.
// Written and compiled in the code round; it runs only on a gfx1151 device
// with about 19 GB free (one engine at a time; labels gpu, RESOURCE_LOCK
// muse_glimmer_gpu). Gates F-1 to F-4 are those of plans/muse-quant-2.md
// section 1.1, written before any run.
//
// Inputs: GUFO_MUSE_GLIMMER_GGUF_FILE (the main GGUF), else the directory
// GUFO_MUSE_GLIMMER_GGUF; GUFO_MUSE_GLIMMER_Q4_REFERENCE (the llama.cpp
// capture of that file: its directory with DONE, or capture.safetensors).
// Exit 77 when either is missing. Optional: GUFO_MUSE_GLIMMER_FAST_CHUNK
// (rows per fast chunk, default 1024), GUFO_MUSE_GLIMMER_FAST_OUTPUT=bf16
// (force the BF16 product output), GUFO_MUSE_GLIMMER_DUMP (prefix of the two
// dumps, default muse_glimmer_q4_prefill in the working directory).
//
// 1. Exact engine: every chat case of the capture (teacher-forced top-1 and
//    margins of all rows, taps at layers 1, 13, 25, 37, 49, 51 of the last
//    row, the capture's number of greedy ids with their margins); prefill
//    tokens/s at 512 and 1,925 ids.
// 2. Fast engine with the minimum lowered to 16 rows, so every case (46 to
//    110 ids; the served minimum is 96) is read through the fast route:
//    F-1 teacher-forced top-1 against the capture, 100% where the capture's
//    margin is >= 1.0 and >= 97% over all positions;
//    F-2 greedy ids equal to the exact engine's on at least 6 of 8 cases,
//    every difference at an exact-route margin < 0.5 (reported; per the plan
//    the option ships on F-1 and F-4);
//    F-3 relative L2 distance of the taps, fast to exact (reported; expected
//    below 3e-2);
//    F-4 no NaN or Inf in any logit or tap of steps 1 to 4.
//    Both engines' results are written as dumps in the capture's names for
//    tools/compare_reference.py (--gates L-T2,L-T3).
// 3. Fast engine with the served settings (minimum 96, chunk 1024): prefill
//    tokens/s at 512 and 1,925 ids; then 512 ids (fast) followed by a 16-row
//    append (exact route, below the minimum): the logits of the 16 rows.
// 4. A second engine built the same way repeats step 3's appends: the 16
//    rows' logits must equal step 3's bit for bit.
// Exit 1 when F-1, F-4 or step 4 fails.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/gguf/hip/gguf_engine_hip.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "tests/support/capture_io.hpp"

namespace {
namespace fs = std::filesystem;
namespace nm = muse_glimmer::numerics;
using muse_glimmer::AppendOptions;
using muse_glimmer::GgufEngine;
using muse_glimmer::GgufEngineOptions;
using muse_glimmer::PrefillRoute;
using muse_glimmer::TapOutput;
using muse_glimmer::TapRows;
using muse_glimmer::testing::Safetensors;
using muse_glimmer::testing::SafetensorsWriter;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kTapLayers[] = {1, 13, 25, 37, 49, 51};
constexpr double kT2Margin = 1.0, kT2All = 0.97, kT3Margin = 0.5;
constexpr std::size_t kF2Cases = 6;

double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

bool Finite(std::span<const float> values) {
  return std::all_of(values.begin(), values.end(),
                     [](float v) { return std::isfinite(v); });
}

double RelL2(std::span<const float> a, std::span<const float> b) {
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = double(a[i]) - double(b[i]);
    diff += d * d;
    norm += double(b[i]) * double(b[i]);
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

std::vector<std::int32_t> SyntheticIds(std::size_t n, std::size_t offset = 0) {
  // The ids of the speed payloads: ordinary token ids, a fixed pattern.
  std::vector<std::int32_t> ids(n);
  for (std::size_t i = 0; i < n; ++i)
    ids[i] = static_cast<std::int32_t>(1000 + ((i + offset) * 37) % 50000);
  return ids;
}

struct CaseResult {
  std::vector<std::int32_t> top1;
  std::vector<float> margin;
  std::vector<float> logits_last;
  std::vector<float> taps;  // 6 x hidden
  std::vector<std::int32_t> greedy;
  std::vector<float> greedy_margin;
  bool finite = true;
};

CaseResult RunCase(GgufEngine& engine, std::span<const std::int32_t> ids,
                   std::size_t greedy_count) {
  const auto& t = engine.config();
  CaseResult result;
  AppendOptions options;
  for (const auto l : kTapLayers)
    options.taps.layer_mask |= std::uint64_t{1} << l;
  options.taps.rows = TapRows::kLast;
  engine.Reset();
  TapOutput taps;
  engine.Append(ids, options, &taps);
  const auto all = engine.AllLogits();
  result.finite = Finite(all);
  for (const auto& layer : taps.layers) {
    result.finite = result.finite && Finite(layer.values);
    result.taps.insert(result.taps.end(), layer.values.begin(),
                       layer.values.end());
  }
  for (std::size_t r = 0; r < ids.size(); ++r) {
    std::span<const float> row(all.data() + r * t.vocab, t.vocab);
    const auto top = nm::TopKLowest(row, 2);
    result.top1.push_back(top[0].first);
    result.margin.push_back(top[0].second - top[1].second);
  }
  result.logits_last.assign(all.end() - static_cast<std::ptrdiff_t>(t.vocab),
                            all.end());
  auto logits = result.logits_last;
  for (std::size_t i = 0; i < greedy_count; ++i) {
    const auto top = nm::TopKLowest(logits, 2);
    result.greedy.push_back(top[0].first);
    result.greedy_margin.push_back(top[0].second - top[1].second);
    if (i + 1 == greedy_count || engine.Length() == engine.ContextLimit())
      break;
    const std::int32_t next = top[0].first;
    engine.Append(std::span(&next, 1), {}, nullptr);
    logits = engine.LastLogits();
    result.finite = result.finite && Finite(logits);
  }
  return result;
}

struct Speed {
  double seconds = 0.0;
  bool finite = true;
};

// Prefill of `n` synthetic ids, timed through the last row's logits.
Speed Prefill(GgufEngine& engine, std::size_t n) {
  const auto ids = SyntheticIds(n);
  engine.Reset();
  engine.Synchronize();
  const auto start = Clock::now();
  engine.Append(ids, {}, nullptr);
  const auto logits = engine.LastLogits();
  Speed speed;
  speed.seconds = Seconds(start);
  speed.finite = Finite(logits);
  return speed;
}

std::unique_ptr<GgufEngine> Open(const muse_glimmer::GgufFiles& files,
                                 const GgufEngineOptions& options,
                                 const char* label) {
  const auto start = Clock::now();
  auto engine = GgufEngine::Open(files, options);
  const auto& r = engine->load_report();
  std::printf(
      "[%s] open %.1f s; claim %llu bytes; device free %zu -> %zu of %zu; "
      "prefill %s",
      label, Seconds(start), static_cast<unsigned long long>(r.claim.Total()),
      r.device_free_before, r.device_free_after, r.device_total,
      std::string(muse_glimmer::PrefillRouteName(options.prefill)).c_str());
  if (options.prefill == PrefillRoute::kFast)
    std::printf(
        " (minimum %zu rows, chunk %zu, product output %s, %llu "
        "bytes allocated)",
        options.fast_min_rows, options.fast_chunk_rows, r.fast_output.c_str(),
        static_cast<unsigned long long>(r.fast_allocated_bytes));
  std::printf("\n");
  return engine;
}

void WriteDump(const fs::path& path, const std::vector<std::string>& cases,
               const std::map<std::string, std::vector<std::int32_t>>& ids,
               const std::map<std::string, CaseResult>& results,
               std::size_t vocab, std::size_t hidden, const char* route) {
  SafetensorsWriter writer;
  std::vector<std::int32_t> tap_layers(std::begin(kTapLayers),
                                       std::end(kTapLayers));
  writer.Ints("tap_layers", {tap_layers.size()}, tap_layers);
  for (const auto& c : cases) {
    const auto& r = results.at(c);
    const auto n = static_cast<std::uint64_t>(ids.at(c).size());
    writer.Ints("ids." + c, {n}, ids.at(c));
    writer.Ints("top1." + c, {n}, r.top1);
    writer.Floats("device_margin." + c, {n}, r.margin);
    writer.Floats("logits_last." + c, {vocab}, r.logits_last);
    writer.Floats("taps." + c, {std::size(kTapLayers), hidden}, r.taps);
    writer.Ints("greedy." + c, {r.greedy.size()}, r.greedy);
  }
  writer.Metadata("producer", "muse_glimmer.gpu.q4_prefill");
  writer.Metadata("prefill", route);
  writer.Write(path);
  std::cout << "dump (" << route << "): " << path.string() << "\n";
}

int Main() {
  fs::path model;
  if (const char* file = std::getenv("GUFO_MUSE_GLIMMER_GGUF_FILE");
      file && *file) {
    model = file;
  } else if (const char* dir = std::getenv("GUFO_MUSE_GLIMMER_GGUF");
             dir && *dir) {
    const auto found = muse_glimmer::FindMainGguf(dir);
    if (!found)
      throw std::runtime_error(
          "no muse-glimmer GGUF in GUFO_MUSE_GLIMMER_GGUF");
    model = *found;
  }
  const char* reference = std::getenv("GUFO_MUSE_GLIMMER_Q4_REFERENCE");
  if (model.empty() || !reference || !*reference) {
    std::cout << "GUFO_MUSE_GLIMMER_GGUF_FILE (or GUFO_MUSE_GLIMMER_GGUF) and "
                 "GUFO_MUSE_GLIMMER_Q4_REFERENCE are not both set; skipped\n";
    return 77;
  }
  fs::path capture = reference;
  if (fs::is_directory(capture)) {
    if (!fs::exists(capture / "DONE"))
      throw std::runtime_error("reference capture has no DONE marker");
    capture /= "capture.safetensors";
  }
  const char* chunk_env = std::getenv("GUFO_MUSE_GLIMMER_FAST_CHUNK");
  const std::size_t chunk = chunk_env && *chunk_env
                                ? std::stoull(chunk_env)
                                : muse_glimmer::gguf_plan::kFastChunkRows;
  const char* output_env = std::getenv("GUFO_MUSE_GLIMMER_FAST_OUTPUT");
  const bool float_output = !(output_env && std::string(output_env) == "bf16");
  const char* dump_env = std::getenv("GUFO_MUSE_GLIMMER_DUMP");
  const std::string dump =
      dump_env && *dump_env ? dump_env : "muse_glimmer_q4_prefill";

  Safetensors ref(capture);
  std::vector<std::string> cases;
  std::map<std::string, std::vector<std::int32_t>> ids;
  for (const auto& name : ref.Names("greedy."))
    if (name != "greedy.image") {
      cases.push_back(name.substr(7));
      ids[cases.back()] = ref.Ints("ids." + cases.back());
    }
  if (cases.empty())
    throw std::runtime_error("the capture holds no chat case");
  const auto files = muse_glimmer::OpenGgufFiles(model);
  std::cout << model.filename().string() << ": " << files.TypeSummary() << "\n";

  GgufEngineOptions exact_options;
  exact_options.keep_all_rows = true;
  exact_options.log = [](std::string_view line) { std::cout << line << "\n"; };
  auto fast_options = exact_options;
  fast_options.prefill = PrefillRoute::kFast;
  fast_options.fast_chunk_rows = chunk;
  fast_options.fast_float_output = float_output;
  auto forced_options = fast_options;
  forced_options.fast_min_rows = 16;

  bool finite = true;
  std::map<std::string, CaseResult> exact, fast;
  Speed exact512, exact1925, fast512, fast1925;
  // ---- 1. exact ----------------------------------------------------------
  {
    auto engine = Open(files, exact_options, "exact");
    for (const auto& c : cases) {
      const auto greedy = ref.Ints("greedy." + c).size();
      if (ids[c].size() + greedy > engine->ContextLimit())
        throw std::runtime_error("case " + c + " does not fit the context");
      exact[c] = RunCase(*engine, ids[c], greedy);
      finite = finite && exact[c].finite;
    }
    exact512 = Prefill(*engine, 512);
    exact1925 = Prefill(*engine, 1925);
    finite = finite && exact512.finite && exact1925.finite;
    WriteDump(dump + "-exact.safetensors", cases, ids, exact,
              engine->config().vocab, engine->config().hidden, "exact");
  }
  // ---- 2. fast, every case through the fast route -------------------------
  std::size_t f1_confident = 0, f1_confident_agree = 0, f1_all = 0,
              f1_all_agree = 0, exact_confident_agree = 0, exact_all_agree = 0;
  std::size_t f2_identical = 0;
  bool f2_late = true;
  double f3_worst = 0.0;
  {
    auto engine = Open(files, forced_options, "fast, minimum 16");
    std::printf("%-12s %5s  %-22s %-22s %-28s %-10s %s\n", "case", "ids",
                "F-1 margin>=1 / all", "(exact route)", "F-2 greedy vs exact",
                "F-3 max", "F-4");
    for (const auto& c : cases) {
      const auto greedy = ref.Ints("greedy." + c).size();
      fast[c] = RunCase(*engine, ids[c], greedy);
      const auto& f = fast[c];
      const auto& e = exact[c];
      finite = finite && f.finite;
      const auto top1 = ref.Ints("top1." + c);
      const auto margin = ref.Floats("margin." + c);
      std::size_t conf = 0, conf_agree = 0, agree = 0, e_conf_agree = 0,
                  e_agree = 0;
      for (std::size_t i = 0; i < top1.size() && i < f.top1.size(); ++i) {
        const bool same = f.top1[i] == top1[i];
        const bool e_same = e.top1[i] == top1[i];
        agree += same;
        e_agree += e_same;
        if (margin[i] >= kT2Margin) {
          ++conf;
          conf_agree += same;
          e_conf_agree += e_same;
        }
      }
      f1_confident += conf;
      f1_confident_agree += conf_agree;
      f1_all += top1.size();
      f1_all_agree += agree;
      exact_confident_agree += e_conf_agree;
      exact_all_agree += e_agree;
      std::size_t first = 0;
      while (first < f.greedy.size() && first < e.greedy.size() &&
             f.greedy[first] == e.greedy[first])
        ++first;
      const bool identical =
          first == f.greedy.size() && f.greedy.size() == e.greedy.size();
      std::string f2 = "identical";
      if (identical) {
        ++f2_identical;
      } else {
        const double m =
            first < e.greedy_margin.size() ? e.greedy_margin[first] : 0.0;
        f2_late = f2_late && m < kT3Margin;
        char text[64];
        std::snprintf(text, sizeof text, "differs at %zu (margin %.3f)", first,
                      m);
        f2 = text;
      }
      double worst = 0.0;
      const auto hidden = engine->config().hidden;
      for (std::size_t l = 0; l < std::size(kTapLayers); ++l)
        worst = std::max(worst,
                         RelL2(std::span(f.taps).subspan(l * hidden, hidden),
                               std::span(e.taps).subspan(l * hidden, hidden)));
      f3_worst = std::max(f3_worst, worst);
      char f1[32], ex[32];
      std::snprintf(f1, sizeof f1, "%zu/%zu  %zu/%zu", conf_agree, conf, agree,
                    top1.size());
      std::snprintf(ex, sizeof ex, "%zu/%zu  %zu/%zu", e_conf_agree, conf,
                    e_agree, top1.size());
      std::printf("%-12s %5zu  %-22s %-22s %-28s %-10.2e %s\n", c.c_str(),
                  ids[c].size(), f1, ex, f2.c_str(), worst,
                  f.finite ? "finite" : "NaN/Inf");
    }
    WriteDump(dump + "-fast.safetensors", cases, ids, fast,
              engine->config().vocab, engine->config().hidden,
              "fast, minimum 16");
  }
  // ---- 3. fast, served settings: speed and the 16-row append --------------
  const auto p512 = SyntheticIds(512);
  const auto p16 = SyntheticIds(16, 512);
  std::vector<float> rows16_a, rows16_b, rows16_repeat;
  const auto prefix_then_16 = [&](GgufEngine& engine) {
    engine.Reset();
    engine.Append(p512, {}, nullptr);
    engine.Append(p16, {}, nullptr);
    return engine.AllLogits();
  };
  {
    auto engine = Open(files, fast_options, "fast, served settings, A");
    fast512 = Prefill(*engine, 512);
    fast1925 = Prefill(*engine, 1925);
    finite = finite && fast512.finite && fast1925.finite;
    rows16_a = prefix_then_16(*engine);
    rows16_repeat = prefix_then_16(*engine);
    finite = finite && Finite(rows16_a);
  }
  // ---- 4. a second engine built the same way -----------------------------
  {
    auto engine = Open(files, fast_options, "fast, served settings, B");
    rows16_b = prefix_then_16(*engine);
  }

  const bool f1 = f1_confident_agree == f1_confident &&
                  f1_all_agree >= kT2All * double(f1_all);
  const bool f2 = f2_identical >= std::min(kF2Cases, cases.size()) && f2_late;
  const bool bits_two_engines = rows16_a == rows16_b;
  const bool bits_repeat = rows16_a == rows16_repeat;
  std::printf(
      "F-1 (L-T2 with fast): %s: margin >= %.1f %zu/%zu, all %zu/%zu "
      "(%.2f%%); exact route %zu/%zu, %zu/%zu\n",
      f1 ? "pass" : "FAIL", kT2Margin, f1_confident_agree, f1_confident,
      f1_all_agree, f1_all, 100.0 * double(f1_all_agree) / double(f1_all),
      exact_confident_agree, f1_confident, exact_all_agree, f1_all);
  std::printf(
      "F-2 (greedy fast vs exact): %s: %zu of %zu identical, every "
      "difference at an exact margin < %.1f: %s (reported; the option ships "
      "on F-1 and F-4)\n",
      f2 ? "pass" : "FAIL", f2_identical, cases.size(), kT3Margin,
      f2_late ? "yes" : "no");
  std::printf(
      "F-3 (taps fast to exact, relative L2): worst %.3e (reported; "
      "expected below 3e-2)\n",
      f3_worst);
  std::printf("F-4 (no NaN or Inf): %s\n", finite ? "pass" : "FAIL");
  const auto rate = [](std::size_t n, const Speed& s) {
    return s.seconds > 0 ? double(n) / s.seconds : 0.0;
  };
  std::printf(
      "prefill tokens/s (through the last row's logits): exact 512 %.1f "
      "(%.2f s), 1925 %.1f (%.2f s); fast 512 %.1f (%.2f s), 1925 %.1f "
      "(%.2f s); fast chunk %zu\n",
      rate(512, exact512), exact512.seconds, rate(1925, exact1925),
      exact1925.seconds, rate(512, fast512), fast512.seconds,
      rate(1925, fast1925), fast1925.seconds, chunk);
  std::printf(
      "16-row append after a fast 512-row prefill: bits equal across two "
      "engines: %s; repeated in one engine: %s\n",
      bits_two_engines ? "yes" : "NO", bits_repeat ? "yes" : "NO");
  const bool ok = f1 && finite && bits_two_engines;
  std::cout << "muse_glimmer.gpu.q4_prefill: "
            << (ok ? "pass (F-1, F-4, bits)" : "FAILED") << "\n";
  return ok ? 0 : 1;
}

}  // namespace

int main() {
  try {
    return Main();
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.gpu.q4_prefill: " << error.what() << "\n";
    return 1;
  }
}
