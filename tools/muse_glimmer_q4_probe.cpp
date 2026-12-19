// muse_glimmer_q4_probe (own work, MIT): a test-role tool that runs the GGUF
// engine on token ids and writes what it computed as safetensors in the
// capture layout (<kind>.<case>), for bisecting a parity failure and for
// timing. Never part of a provider. Adapted from tools/muse_glimmer_probe.cpp
// (same author).
//
//   muse_glimmer_q4_probe --gguf FILE|DIR [--tiny]
//       (--ids-file CAPTURE.safetensors [--case NAME]... | --ids 1,2,3)
//       --out DUMP.safetensors
//       [--taps none|last|all] [--tap-layers all|1,13,25,...]
//       [--logits last|all] [--greedy N] [--context N]
//       [--kv f16|f32|q4-global] [--grouped 0|1] [--gemv 0|1]
//       [--replay-in EXACT.safetensors --replay-layers all|1,13,...]
//
// --taps all dumps the output of every layer (all 52 unless --tap-layers
// narrows them) at every position: taps.<case> [layers][T][H]. It is the
// device half of the bisect (tools/bisect_layers.py; payload
// muse-q2-bisect.sh); --taps last keeps one row per layer.
// --replay-in turns on the one-layer replay: for each listed layer L the
// engine runs layer L alone on the input rows resid.<case> of layer L - 1
// from EXACT (tools/reference/exact_layers.cpp; for L = 0 the embedded rows)
// and the dump gets replay.<case> [layers][T][H] and replay_layers [layers].
// A replay needs no --taps and runs before the ordinary forward.

//       [--prefill exact|fast] [--fast-chunk N] [--fast-min-rows N]
//       [--fast-output fp32|bf16] [--profile] [--w4a8]
//
// --gemv 0 turns off the single-row GEMV route of one-token appends and the
// one-row head (GgufEngineOptions::gemv_decode, on by default).
// --prefill fast reads prompts of at least --fast-min-rows (default 96) ids
// through the fast route in chunks of --fast-chunk rows (default 1024; a
// multiple of 64 up to 4096, 2048 to compare); --fast-output bf16 forces the
// BF16 product output (default: FP32 where hipBLASLt has it). --profile
// prints the time per stage of each case's prefill (with its last-row head)
// and of its first greedy step (needs --greedy 2 or more); every stage
// boundary then waits for the device, so profiled totals are slower than
// unprofiled ones and only the split is meant.
// --gguf names the main GGUF or the directory holding it; --tiny accepts a
// test model of other dimensions (the official dimensions are required
// otherwise). --ids-file reads the ids.<case> tensors of a capture (all of
// them unless --case is given); --ids gives one case named "probe". Per case
// the dump holds ids.<case> [T] I32, taps.<case> [layers][rows][H] F32
// (rows = 1 for --taps last), logits.<case> [T][V] F32 or logits_last.<case>
// [V] F32, top1.<case> [T] I32 with --logits all, and greedy.<case> [N] I32;
// tap_layers [layers] I32 once. It prints the device memory claim before
// loading, load time, device memory before and after loading, and prefill
// and decode timing per case.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <sstream>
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
using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

std::vector<std::size_t> ParseList(const std::string& text) {
  std::vector<std::size_t> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ','))
    if (!item.empty())
      values.push_back(std::stoull(item));
  return values;
}

struct Arguments {
  fs::path gguf, ids_file, out;
  bool tiny = false;
  std::vector<std::string> cases;
  std::string ids, taps = "last", tap_layers = "all", logits = "last",
                   kv = "f16";
  fs::path replay_in;
  std::string replay_layers = "all";
  std::size_t greedy = 0, context = 8192;
  bool grouped = muse_glimmer::GgufEngineOptions{}.grouped;
  bool gemv = muse_glimmer::GgufEngineOptions{}.gemv_decode;
  std::string prefill = "exact", fast_output = "fp32";
  std::size_t fast_chunk = muse_glimmer::gguf_plan::kFastChunkRows;
  std::size_t fast_min_rows = muse_glimmer::gguf_plan::kFastMinRows;
  bool profile = false;
  bool w4a8 = false;
};

Arguments Parse(int argc, char** argv) {
  Arguments a;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--tiny") {
      a.tiny = true;
      continue;
    }
    if (flag == "--w4a8") {
      a.w4a8 = true;
      continue;
    }
    if (flag == "--profile") {
      a.profile = true;
      continue;
    }
    if (i + 1 >= argc)
      throw std::invalid_argument("missing value after " + flag);
    const std::string value = argv[++i];
    if (flag == "--gguf")
      a.gguf = value;
    else if (flag == "--ids-file")
      a.ids_file = value;
    else if (flag == "--case")
      a.cases.push_back(value);
    else if (flag == "--ids")
      a.ids = value;
    else if (flag == "--out")
      a.out = value;
    else if (flag == "--taps")
      a.taps = value;
    else if (flag == "--tap-layers")
      a.tap_layers = value;
    else if (flag == "--logits")
      a.logits = value;
    else if (flag == "--greedy")
      a.greedy = std::stoull(value);
    else if (flag == "--context")
      a.context = std::stoull(value);
    else if (flag == "--kv")
      a.kv = value;
    else if (flag == "--replay-in")
      a.replay_in = value;
    else if (flag == "--replay-layers")
      a.replay_layers = value;
    else if (flag == "--grouped")
      a.grouped = value == "1";
    else if (flag == "--gemv")
      a.gemv = value == "1";
    else if (flag == "--prefill")
      a.prefill = value;
    else if (flag == "--fast-chunk")
      a.fast_chunk = std::stoull(value);
    else if (flag == "--fast-min-rows")
      a.fast_min_rows = std::stoull(value);
    else if (flag == "--fast-output")
      a.fast_output = value;
    else
      throw std::invalid_argument("unknown flag " + flag);
  }
  if (a.gguf.empty())
    throw std::invalid_argument("--gguf is required");
  if (a.ids_file.empty() == a.ids.empty())
    throw std::invalid_argument("give exactly one of --ids-file and --ids");
  if (a.out.empty())
    throw std::invalid_argument("--out is required");
  if (a.taps != "none" && a.taps != "last" && a.taps != "all")
    throw std::invalid_argument("--taps must be none, last or all");
  if (a.logits != "last" && a.logits != "all")
    throw std::invalid_argument("--logits must be last or all");
  if (a.kv != "f16" && a.kv != "f32" && a.kv != "q4-global")
    throw std::invalid_argument("--kv must be f16, f32 or q4-global");
  if (a.prefill != "exact" && a.prefill != "fast")
    throw std::invalid_argument("--prefill must be exact or fast");
  if (a.fast_output != "fp32" && a.fast_output != "bf16")
    throw std::invalid_argument("--fast-output must be fp32 or bf16");
  return a;
}

int Main(int argc, char** argv) {
  const auto a = Parse(argc, argv);
  std::map<std::string, std::vector<std::int32_t>> inputs;
  if (!a.ids.empty()) {
    std::vector<std::int32_t> ids;
    for (const auto v : ParseList(a.ids))
      ids.push_back(static_cast<std::int32_t>(v));
    inputs["probe"] = ids;
  } else {
    muse_glimmer::testing::Safetensors file(a.ids_file);
    if (a.cases.empty()) {
      for (const auto& name : file.Names("ids."))
        inputs[name.substr(4)] = file.Ints(name);
    } else {
      for (const auto& c : a.cases)
        inputs[c] = file.Ints("ids." + c);
    }
  }
  if (inputs.empty())
    throw std::invalid_argument("no ids to run");

  auto model = a.gguf;
  if (fs::is_directory(model)) {
    const auto found = muse_glimmer::FindMainGguf(model);
    if (!found)
      throw std::invalid_argument("no muse-glimmer GGUF in " + model.string());
    model = *found;
  }
  muse_glimmer::GgufOpenOptions open;
  open.require_official = !a.tiny;
  const auto files = muse_glimmer::OpenGgufFiles(model, open);
  std::cout << model.filename().string() << ": " << files.tensors.size()
            << " tensors (" << files.TypeSummary() << ")\n";

  muse_glimmer::GgufEngineOptions options;
  options.context = a.context;
  options.kv_fp32 = a.kv == "f32";
  options.q4_kv = a.kv == "q4-global";
  options.keep_all_rows = a.logits == "all";
  options.grouped = a.grouped;
  options.gemv_decode = a.gemv;
  options.prefill = muse_glimmer::ParsePrefillRoute(a.prefill);
  options.fast_chunk_rows = a.fast_chunk;
  options.fast_min_rows = a.fast_min_rows;
  options.fast_float_output = a.fast_output == "fp32";
  options.stage_timers = a.profile;
  options.w4a8 = a.w4a8;
  options.log = [](std::string_view line) { std::cout << line << "\n"; };
  std::printf(
      "options: kv %s, grouped %d, gemv_decode %d, prefill %s (chunk %zu, "
      "minimum %zu rows, output %s), profile %d\n",
      a.kv.c_str(), int(options.grouped), int(options.gemv_decode),
      a.prefill.c_str(), options.fast_chunk_rows, options.fast_min_rows,
      a.fast_output.c_str(), int(options.stage_timers));
  const auto open_start = Clock::now();
  auto engine = muse_glimmer::GgufEngine::Open(files, options);
  const auto& report = engine->load_report();
  std::printf(
      "load: %.2f s total, weights %.2f s (%.2f GB/s), %llu weight "
      "bytes resident\n",
      Seconds(open_start), report.load_seconds,
      report.load_seconds > 0
          ? double(report.resident_weight_bytes) / report.load_seconds / 1e9
          : 0.0,
      static_cast<unsigned long long>(report.resident_weight_bytes));
  std::printf(
      "device memory: %zu free of %zu before loading, %zu free after "
      "(claim %llu bytes, measured %zu)\n",
      report.device_free_before, report.device_total, report.device_free_after,
      static_cast<unsigned long long>(report.claim.Total()),
      report.device_free_before - report.device_free_after);
  if (options.prefill == muse_glimmer::PrefillRoute::kFast)
    std::printf("fast prefill: product output %s, %llu bytes allocated\n",
                report.fast_output.c_str(),
                static_cast<unsigned long long>(report.fast_allocated_bytes));
  const auto& t = engine->config();

  std::vector<std::int32_t> layers;
  if (a.taps != "none") {
    if (a.tap_layers == "all") {
      for (std::size_t l = 0; l < t.layers; ++l)
        layers.push_back(static_cast<std::int32_t>(l));
    } else {
      for (const auto l : ParseList(a.tap_layers)) {
        if (l >= t.layers)
          throw std::invalid_argument("tap layer out of range");
        layers.push_back(static_cast<std::int32_t>(l));
      }
      std::sort(layers.begin(), layers.end());
      layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    }
  }
  muse_glimmer::AppendOptions append;
  for (const auto l : layers)
    append.taps.layer_mask |= std::uint64_t{1} << l;
  append.taps.rows = a.taps == "all" ? muse_glimmer::TapRows::kAll
                                     : muse_glimmer::TapRows::kLast;

  muse_glimmer::testing::SafetensorsWriter writer;
  writer.Ints("tap_layers", {layers.size()}, layers);
  std::optional<muse_glimmer::testing::Safetensors> exact;
  std::vector<std::size_t> replay;
  if (!a.replay_in.empty()) {
    exact.emplace(a.replay_in);
    if (a.replay_layers == "all") {
      for (std::size_t l = 0; l < t.layers; ++l)
        replay.push_back(l);
    } else {
      replay = ParseList(a.replay_layers);
    }
    std::vector<std::int32_t> listed(replay.begin(), replay.end());
    writer.Ints("replay_layers", {listed.size()}, listed);
  }
  for (const auto& [c, ids] : inputs) {
    if (exact) {
      const auto n = static_cast<std::size_t>(ids.size());
      const auto resid = exact->Floats("resid." + c);
      const auto exact_ids = exact->Ints("ids." + c);
      if (exact_ids != ids)
        throw std::invalid_argument("replay: the ids of " + c +
                                    " differ from the exact run's");
      if (resid.size() % (n * t.hidden) != 0)
        throw std::invalid_argument("replay: resid." + c + " has another size");
      std::vector<float> all_out;
      for (const auto l : replay) {
        std::vector<float> input;
        if (l == 0) {
          input = engine->EmbedRows(ids);
        } else {
          if ((l - 1 + 1) * n * t.hidden > resid.size())
            throw std::invalid_argument("replay: the exact run lacks layer " +
                                        std::to_string(l - 1));
          input.assign(resid.begin() + (l - 1) * n * t.hidden,
                       resid.begin() + l * n * t.hidden);
        }
        engine->Reset();
        const auto out = engine->ReplayLayer(l, input, n);
        engine->Reset();
        all_out.insert(all_out.end(), out.begin(), out.end());
      }
      writer.Floats("replay." + c, {replay.size(), n, t.hidden}, all_out);
      std::printf("replay %s: %zu layers x %zu rows\n", c.c_str(),
                  replay.size(), n);
    }
    engine->Reset();
    muse_glimmer::TapOutput taps;
    engine->ResetProfile();
    auto start = Clock::now();
    engine->Append(ids, append, layers.empty() ? nullptr : &taps);
    engine->Synchronize();
    const double prefill = Seconds(start);
    std::vector<float> last;
    const auto n = static_cast<std::uint64_t>(ids.size());
    writer.Ints("ids." + c, {n}, ids);
    if (a.logits == "all") {
      const auto all = engine->AllLogits();
      std::vector<std::int32_t> top1;
      for (std::size_t r = 0; r < ids.size(); ++r)
        top1.push_back(nm::ArgmaxLowest(
            std::span<const float>(all.data() + r * t.vocab, t.vocab)));
      writer.Floats("logits." + c, {n, t.vocab}, all);
      writer.Ints("top1." + c, {n}, top1);
      last.assign(all.end() - static_cast<std::ptrdiff_t>(t.vocab), all.end());
    } else {
      last = engine->LastLogits();
      writer.Floats("logits_last." + c, {t.vocab}, last);
    }
    if (a.profile)
      std::cout << "profile: prefill of case " << c << " (" << ids.size()
                << " rows, route " << a.prefill << ", with the "
                << (a.logits == "all" ? "all-row" : "last-row") << " head)\n"
                << muse_glimmer::DescribeProfile(engine->Profile());
    if (!layers.empty()) {
      std::vector<float> stacked;
      for (const auto& layer : taps.layers)
        stacked.insert(stacked.end(), layer.values.begin(), layer.values.end());
      writer.Floats("taps." + c, {layers.size(), taps.rows, t.hidden}, stacked);
    }
    start = Clock::now();
    std::vector<std::int32_t> greedy;
    for (std::size_t i = 0; i < a.greedy; ++i) {
      const std::int32_t next = nm::ArgmaxLowest(last);
      greedy.push_back(next);
      if (i + 1 == a.greedy || engine->Length() == engine->ContextLimit())
        break;
      if (a.profile && i == 0)
        engine->ResetProfile();
      engine->Append(std::span(&next, 1), {}, nullptr);
      last = engine->LastLogits();
      if (a.profile && i == 0)
        std::cout << "profile: one decode step of case " << c
                  << " (one row, with the head)\n"
                  << muse_glimmer::DescribeProfile(engine->Profile());
    }
    engine->Synchronize();
    const double decode = Seconds(start);
    if (a.greedy)
      writer.Ints("greedy." + c, {greedy.size()}, greedy);
    std::printf(
        "case %s: %zu tokens prefill %.3f s (%.1f tok/s); %zu greedy "
        "in %.3f s (%.2f tok/s)\n",
        c.c_str(), ids.size(), prefill, double(ids.size()) / prefill,
        greedy.size(), decode,
        greedy.size() > 1 ? double(greedy.size() - 1) / decode : 0.0);
  }
  writer.Metadata("producer", "muse_glimmer_q4_probe");
  writer.Metadata("context", std::to_string(engine->ContextLimit()));
  writer.Metadata("kv_cache", options.q4_kv     ? "q4-global"
                              : options.kv_fp32 ? "fp32"
                                                : "binary16");
  writer.Metadata("grouped", options.grouped ? "1" : "0");
  writer.Metadata("prefill", a.prefill);
  if (options.w4a8)
    writer.Metadata("activation", "w4a8");
  if (options.prefill == muse_glimmer::PrefillRoute::kFast) {
    writer.Metadata("fast_chunk_rows", std::to_string(options.fast_chunk_rows));
    writer.Metadata("fast_min_rows", std::to_string(options.fast_min_rows));
    writer.Metadata("fast_output", engine->load_report().fast_output);
  }
  writer.Write(a.out);
  std::cout << "wrote " << a.out.string() << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Main(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer_q4_probe: " << error.what() << "\n";
    return 1;
  }
}
