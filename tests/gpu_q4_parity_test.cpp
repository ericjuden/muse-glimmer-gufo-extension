// muse_glimmer.gpu.q4_parity (own work, MIT): the GGUF engine on a real
// unsloth file (GUFO_MUSE_GLIMMER_GGUF_FILE: UD-Q4_K_XL, UD-Q5_K_XL or
// UD-Q6_K_XL; or GUFO_MUSE_GLIMMER_GGUF, the 0.3.0 directory) against the
// llama.cpp capture of the same file (q4v1, q5v1, q6v1:
// --ref-dir DIR, else GUFO_MUSE_GLIMMER_Q4_REFERENCE; the capture directory
// or its capture.safetensors). Written and compiled in the code round; it runs only
// on a gfx1151 device with about 18 GB free (labels gpu, RESOURCE_LOCK
// muse_glimmer_gpu). Exit 77 when either variable is unset. Adapted from
// tests/gpu_parity_test.cpp (same author).
//
// For every case of the capture (a greedy.<case> tensor, "image" excluded)
// it prefills the capture's ids with taps at the layers q4v1 captures
// (l_out-1, 13, 25, 37, 49, 51; last row), decodes as many greedy ids as the
// capture holds, and writes a device dump with the capture's names:
//   ids.<case> [T] I32, top1.<case> [T] I32 (teacher-forced argmax, lowest id
//   on ties), logits_last.<case> [V] F32, taps.<case> [6][H] F32,
//   greedy.<case> [N] I32, and the device's own device_margin.<case> [T] F32
//   and greedy_repeat.<case> [N] I32.
// tools/compare_reference.py scores that dump for Q-T2, Q-T3 and Q-T5. This
// test checks Q-T4 itself: a second run of every case (Reset, prefill,
// decode) must give identical greedy ids and bit-identical last logits.
// The dump goes to GUFO_MUSE_GLIMMER_DUMP, else
// muse_glimmer_q4_parity_dump.safetensors in the working directory.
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

#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/gguf/hip/gguf_engine_hip.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "tests/support/capture_io.hpp"
#include "tests/support/muse_files_env.hpp"

namespace {
namespace fs = std::filesystem;
namespace nm = muse_glimmer::numerics;
using muse_glimmer::AppendOptions;
using muse_glimmer::GgufEngine;
using muse_glimmer::TapOutput;
using muse_glimmer::TapRows;
using muse_glimmer::testing::Safetensors;
using muse_glimmer::testing::SafetensorsWriter;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kTapLayers[] = {1, 13, 25, 37, 49, 51};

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

int Main(int argc, char** argv) {
  const char* reference = std::getenv("GUFO_MUSE_GLIMMER_Q4_REFERENCE");
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--ref-dir" && i + 1 < argc)
      reference = argv[++i];
    else
      throw std::invalid_argument("usage: muse_glimmer_gpu_q4_parity_test "
                                  "[--ref-dir CAPTURE_DIR]");
  }
  if (!muse_test::AnyMainConfigured() || !reference || !*reference) {
    std::cout << "GUFO_MUSE_GLIMMER_GGUF_FILE (or GUFO_MUSE_GLIMMER_GGUF) and "
                 "--ref-dir (or GUFO_MUSE_GLIMMER_Q4_REFERENCE) are not both "
                 "set; skipped\n";
    return 77;
  }
  fs::path capture = reference;
  if (fs::is_directory(capture)) {
    if (!fs::exists(capture / "DONE"))
      throw std::runtime_error("reference capture has no DONE marker");
    capture /= "capture.safetensors";
  }
  const char* dump_env = std::getenv("GUFO_MUSE_GLIMMER_DUMP");
  const fs::path dump =
      dump_env && *dump_env
          ? fs::path(dump_env)
          : fs::path("muse_glimmer_q4_parity_dump.safetensors");

  Safetensors ref(capture);
  std::vector<std::string> cases;
  for (const auto& name : ref.Names("greedy."))
    if (name != "greedy.image")
      cases.push_back(name.substr(7));
  if (cases.empty())
    throw std::runtime_error("the capture holds no chat case");

  auto main = muse_test::MainFileVariable();
  if (!main)
    main = muse_glimmer::FindMainGguf(*muse_test::DirectoryVariable());
  if (!main)
    throw std::runtime_error(
        "no muse-glimmer GGUF in GUFO_MUSE_GLIMMER_GGUF_FILE or "
        "GUFO_MUSE_GLIMMER_GGUF");
  const auto files = muse_glimmer::OpenGgufFiles(*main);
  std::cout << "file: " << main->filename().string() << " ("
            << files.TypeSummary() << ", " << files.weight_bytes
            << " weight bytes)\n";
  muse_glimmer::GgufEngineOptions options;
  options.keep_all_rows = true;
  // Diagnostics (never a served path): GUFO_MUSE_GLIMMER_Q4_EMULATE_Q8K=1
  // rounds every projection input through llama.cpp's Q8_K activation
  // format; GUFO_MUSE_GLIMMER_Q4_EMULATE_FA16=1 runs attention with the
  // arithmetic of llama.cpp's CPU flash attention on a binary16 cache; with
  // GUFO_MUSE_GLIMMER_Q4_GEMV=0 every product is a sixteen-row launch.
  const char* emulate = std::getenv("GUFO_MUSE_GLIMMER_Q4_EMULATE_Q8K");
  options.emulate_q8k_activations = emulate && std::string(emulate) == "1";
  const char* fa16 = std::getenv("GUFO_MUSE_GLIMMER_Q4_EMULATE_FA16");
  options.emulate_llama_cpu_attention = fa16 && std::string(fa16) == "1";
  const char* gemv = std::getenv("GUFO_MUSE_GLIMMER_Q4_GEMV");
  if (gemv && std::string(gemv) == "0")
    options.gemv_decode = false;
  std::printf(
      "options: grouped %d, gemv_decode %d, emulate_q8k_activations %d, "
      "emulate_llama_cpu_attention %d\n",
      int(options.grouped), int(options.gemv_decode),
      int(options.emulate_q8k_activations),
      int(options.emulate_llama_cpu_attention));
  options.log = [](std::string_view line) { std::cout << line << "\n"; };
  const auto open_start = Clock::now();
  auto engine = GgufEngine::Open(files, options);
  const auto& report = engine->load_report();
  std::printf(
      "open %.1f s (weights %.1f s); claim %llu bytes; device free %zu -> "
      "%zu of %zu bytes\n",
      Seconds(open_start), report.load_seconds,
      static_cast<unsigned long long>(report.claim.Total()),
      report.device_free_before, report.device_free_after, report.device_total);
  const auto& t = engine->config();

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
    std::printf(
        "case %-16s %4zu tokens: prefill %.2f s (%.1f tok/s), "
        "decode %zu in %.2f s (%.2f tok/s), Q-T4 %s\n",
        c.c_str(), ids.size(), first.prefill_seconds,
        rows / first.prefill_seconds, first.greedy.size(), first.decode_seconds,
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
  writer.Metadata("producer", "muse_glimmer.gpu.q4_parity");
  writer.Metadata("gguf_file", main->filename().string());
  writer.Metadata("tensor_types", files.TypeSummary());
  writer.Metadata("context", std::to_string(engine->ContextLimit()));
  writer.Metadata("kv_cache", "binary16");
  writer.Metadata("grouped", options.grouped ? "1" : "0");
  writer.Metadata("gemv_decode", options.gemv_decode ? "1" : "0");
  writer.Metadata("emulate_q8k_activations",
                  options.emulate_q8k_activations ? "1" : "0");
  writer.Metadata("emulate_llama_cpu_attention",
                  options.emulate_llama_cpu_attention ? "1" : "0");
  writer.Write(dump);
  std::cout << "device dump: " << dump.string() << "\n"
            << "score: tools/compare_reference.py --reference <q4v1 dir> "
               "--device <dump> --gates L-T2,L-T3 (the llama.cpp gates)\n";
  if (failures) {
    std::cout << "muse_glimmer.gpu.q4_parity: Q-T4 FAILED on " << failures
              << " case(s)\n";
    return 1;
  }
  std::cout << "muse_glimmer.gpu.q4_parity: Q-T4 pass; dump written\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Main(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.gpu.q4_parity: " << error.what() << "\n";
    return 1;
  }
}
