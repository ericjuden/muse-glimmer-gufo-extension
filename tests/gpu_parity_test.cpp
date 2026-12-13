// muse_glimmer.gpu.parity (own work, MIT): the HIP engine on the real
// Muse-Glimmer-30B weights (GUFO_MUSE_GLIMMER_MODEL) against the v1
// transformers capture (GUFO_MUSE_GLIMMER_REFERENCE: the capture directory or
// its capture.safetensors). Written and compiled in the code round; it runs
// only on a gfx1151 device with about 57 GB free (labels gpu, RESOURCE_LOCK
// muse_glimmer_gpu). Exit 77 when either variable is unset.
//
// For every chat case of the capture (a greedy.<case> tensor, "image"
// excluded: vision is package P6) it prefills the capture's ids with taps at
// the captured layers (last row), decodes as many greedy ids as the capture
// holds, and writes a device dump with the capture's names:
//   ids.<case> [T] I32, top1.<case> [T] I32 (teacher-forced argmax, lowest id
//   on ties), logits_last.<case> [V] F32, taps.<case> [6][H] F32 (layers 0,
//   13, 25, 37, 50, 51, last position), greedy.<case> [N] I32, and the
//   device's own device_margin.<case> [T] F32 (top-1 minus top-2 logit).
// tools/compare_reference.py scores that dump for T2, T3 and T5. This test
// checks T4 itself: a second run of every case (Reset, prefill, decode) must
// give identical greedy ids and bit-identical last logits.
// The dump goes to GUFO_MUSE_GLIMMER_DUMP, else
// muse_glimmer_parity_dump.safetensors in the working directory.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/hip/engine_hip.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "muse_glimmer/model_files.hpp"
#include "tests/support/capture_io.hpp"

namespace {
namespace fs = std::filesystem;
namespace nm = muse_glimmer::numerics;
using muse_glimmer::AppendOptions;
using muse_glimmer::HipEngine;
using muse_glimmer::TapOutput;
using muse_glimmer::TapRows;
using muse_glimmer::testing::Safetensors;
using muse_glimmer::testing::SafetensorsWriter;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kTapLayers[] = {0, 13, 25, 37, 50, 51};

double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

struct CaseResult {
  std::vector<std::int32_t> top1;
  std::vector<float> margin;
  std::vector<float> logits_last;
  std::vector<float> taps;  // 6 x hidden
  std::vector<std::int32_t> greedy;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
};

CaseResult RunCase(HipEngine& engine, std::span<const std::int32_t> ids,
                   std::size_t greedy_count) {
  const auto& t = engine.text();
  CaseResult result;
  AppendOptions options;
  for (const auto l : kTapLayers)
    options.taps.layer_mask |= std::uint64_t{1} << l;
  options.taps.rows = TapRows::kLast;
  engine.Reset();
  TapOutput taps;
  auto start = Clock::now();
  engine.Append(ids, options, &taps);
  const auto all = engine.AllLogits();
  result.prefill_seconds = Seconds(start);
  for (const auto& layer : taps.layers)
    result.taps.insert(result.taps.end(), layer.values.begin(),
                       layer.values.end());
  for (std::size_t r = 0; r < ids.size(); ++r) {
    std::span<const float> row(all.data() + r * t.vocab, t.vocab);
    const auto top = nm::TopKLowest(row, 2);
    result.top1.push_back(top[0].first);
    result.margin.push_back(top[0].second - top[1].second);
  }
  result.logits_last.assign(all.end() - static_cast<std::ptrdiff_t>(t.vocab),
                            all.end());
  start = Clock::now();
  auto logits = result.logits_last;
  for (std::size_t i = 0; i < greedy_count; ++i) {
    const std::int32_t next = nm::ArgmaxLowest(logits);
    result.greedy.push_back(next);
    if (i + 1 == greedy_count || engine.Length() == engine.ContextLimit())
      break;
    engine.Append(std::span(&next, 1), {}, nullptr);
    logits = engine.LastLogits();
  }
  engine.Synchronize();
  result.decode_seconds = Seconds(start);
  return result;
}

int Main() {
  const char* model = std::getenv("GUFO_MUSE_GLIMMER_MODEL");
  const char* reference = std::getenv("GUFO_MUSE_GLIMMER_REFERENCE");
  if (!model || !*model || !reference || !*reference) {
    std::cout << "GUFO_MUSE_GLIMMER_MODEL and GUFO_MUSE_GLIMMER_REFERENCE "
                 "are not both set; skipped\n";
    return 77;
  }
  fs::path capture = reference;
  if (fs::is_directory(capture)) {
    if (!fs::exists(capture / "DONE"))
      throw std::runtime_error("reference capture has no DONE marker");
    capture /= "capture.safetensors";
  }
  const char* dump_env = std::getenv("GUFO_MUSE_GLIMMER_DUMP");
  const fs::path dump = dump_env && *dump_env
                            ? fs::path(dump_env)
                            : fs::path("muse_glimmer_parity_dump.safetensors");

  Safetensors ref(capture);
  std::vector<std::string> cases;
  for (const auto& name : ref.Names("greedy."))
    if (name != "greedy.image")
      cases.push_back(name.substr(7));
  if (cases.empty())
    throw std::runtime_error("the capture holds no chat case");

  muse_glimmer::ModelFiles files(model);
  muse_glimmer::HipEngineOptions options;
  options.context = muse_glimmer::kDefaultContext;
  options.keep_all_rows = true;
  options.log = [](std::string_view line) { std::cout << line << "\n"; };
  const auto open_start = Clock::now();
  auto engine = HipEngine::Open(files, options);
  const auto& report = engine->load_report();
  std::printf("open %.1f s (weights %.1f s); device free %zu -> %zu of %zu "
              "bytes; prefill chunk %zu rows\n",
              Seconds(open_start), report.load_seconds,
              report.device_free_before, report.device_free_after,
              report.device_total, engine->chunk_rows());
  const auto& t = engine->text();

  SafetensorsWriter writer;
  std::vector<std::int32_t> tap_layers(std::begin(kTapLayers),
                                       std::end(kTapLayers));
  writer.Ints("tap_layers", {tap_layers.size()}, tap_layers);
  int failures = 0;
  for (const auto& c : cases) {
    const auto ids = ref.Ints("ids." + c);
    const auto greedy_count = ref.Ints("greedy." + c).size();
    if (ids.empty() || ids.size() + greedy_count > engine->ContextLimit())
      throw std::runtime_error("case " + c + " does not fit the context");
    const auto first = RunCase(*engine, ids, greedy_count);
    const auto second = RunCase(*engine, ids, greedy_count);
    const bool t4 = first.greedy == second.greedy &&
                    first.logits_last == second.logits_last;
    if (!t4)
      ++failures;
    const double rows = double(ids.size());
    std::printf("case %-16s %4zu tokens: prefill %.2f s (%.1f tok/s), "
                "decode %zu in %.2f s (%.2f tok/s), T4 %s\n",
                c.c_str(), ids.size(), first.prefill_seconds,
                rows / first.prefill_seconds, first.greedy.size(),
                first.decode_seconds,
                first.greedy.size() > 1
                    ? double(first.greedy.size() - 1) / first.decode_seconds
                    : 0.0,
                t4 ? "pass" : "FAIL");
    const auto n = static_cast<std::uint64_t>(ids.size());
    writer.Ints("ids." + c, {n}, ids);
    writer.Ints("top1." + c, {n}, first.top1);
    writer.Floats("device_margin." + c, {n}, first.margin);
    writer.Floats("logits_last." + c, {t.vocab}, first.logits_last);
    writer.Floats("taps." + c, {std::size(kTapLayers), t.hidden}, first.taps);
    writer.Ints("greedy." + c, {first.greedy.size()}, first.greedy);
    writer.Ints("greedy_repeat." + c, {second.greedy.size()}, second.greedy);
  }
  writer.Metadata("producer", "muse_glimmer.gpu.parity");
  writer.Metadata("context", std::to_string(engine->ContextLimit()));
  writer.Metadata("prefill_chunk_rows", std::to_string(engine->chunk_rows()));
  writer.Write(dump);
  std::cout << "device dump: " << dump.string() << "\n"
            << "score: tools/compare_reference.py --reference <capture dir> "
               "--device <dump> --gates T1,T2,T3,T5\n";
  if (failures) {
    std::cout << "muse_glimmer.gpu.parity: T4 FAILED on " << failures
              << " case(s)\n";
    return 1;
  }
  std::cout << "muse_glimmer.gpu.parity: T4 pass; dump written\n";
  return 0;
}

}  // namespace

int main() {
  try {
    return Main();
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.gpu.parity: " << error.what() << "\n";
    return 1;
  }
}
