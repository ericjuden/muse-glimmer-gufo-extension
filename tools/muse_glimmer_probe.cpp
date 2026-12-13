// muse_glimmer_probe (own work, MIT): a test-role tool that runs the HIP
// engine on token ids and writes what it computed as safetensors in the
// capture layout (<kind>.<case>), for bisecting a parity failure and for
// timing. Never part of a provider.
//
//   muse_glimmer_probe --model DIR | --tiny DIR
//       (--ids-file CAPTURE.safetensors [--case NAME]... | --ids 1,2,3)
//       --out DUMP.safetensors
//       [--taps none|last|all] [--tap-layers all|0,13,25,...]
//       [--logits last|all] [--greedy N] [--context N] [--chunk N]
//
// --model opens a full checkpoint directory (ModelFiles), --tiny a tiny test
// model directory (config.json + model.safetensors). --ids-file reads the
// ids.<case> tensors of a capture (all of them unless --case is given);
// --ids gives one case named "probe". Per case the dump holds ids.<case>
// [T] I32, taps.<case> [layers][rows][H] F32 (rows = 1 for --taps last),
// logits.<case> [T][V] F32 or logits_last.<case> [V] F32, top1.<case> [T]
// I32 with --logits all, and greedy.<case> [N] I32; tap_layers [layers] I32
// once. It prints the device memory claim, load time, device memory before
// and after loading, and prefill and decode timing.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/hip/engine_hip.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "muse_glimmer/model_files.hpp"
#include "tests/support/capture_io.hpp"
#include "tests/support/tiny_model.hpp"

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
  fs::path model, tiny, ids_file, out;
  std::vector<std::string> cases;
  std::string ids, taps = "last", tap_layers = "all", logits = "last";
  std::size_t greedy = 0, context = muse_glimmer::kDefaultContext, chunk = 0;
};

Arguments Parse(int argc, char** argv) {
  Arguments a;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 >= argc)
      throw std::invalid_argument("missing value after " + flag);
    const std::string value = argv[++i];
    if (flag == "--model") a.model = value;
    else if (flag == "--tiny") a.tiny = value;
    else if (flag == "--ids-file") a.ids_file = value;
    else if (flag == "--case") a.cases.push_back(value);
    else if (flag == "--ids") a.ids = value;
    else if (flag == "--out") a.out = value;
    else if (flag == "--taps") a.taps = value;
    else if (flag == "--tap-layers") a.tap_layers = value;
    else if (flag == "--logits") a.logits = value;
    else if (flag == "--greedy") a.greedy = std::stoull(value);
    else if (flag == "--context") a.context = std::stoull(value);
    else if (flag == "--chunk") a.chunk = std::stoull(value);
    else throw std::invalid_argument("unknown flag " + flag);
  }
  if (a.model.empty() == a.tiny.empty())
    throw std::invalid_argument("give exactly one of --model and --tiny");
  if (a.ids_file.empty() == a.ids.empty())
    throw std::invalid_argument("give exactly one of --ids-file and --ids");
  if (a.out.empty())
    throw std::invalid_argument("--out is required");
  if (a.taps != "none" && a.taps != "last" && a.taps != "all")
    throw std::invalid_argument("--taps must be none, last or all");
  if (a.logits != "last" && a.logits != "all")
    throw std::invalid_argument("--logits must be last or all");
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

  muse_glimmer::HipEngineOptions options;
  options.context = a.context;
  options.chunk_rows = a.chunk;
  options.keep_all_rows = a.logits == "all";
  options.log = [](std::string_view line) { std::cout << line << "\n"; };
  const auto open_start = Clock::now();
  std::unique_ptr<muse_glimmer::HipEngine> engine;
  if (!a.model.empty()) {
    muse_glimmer::ModelFiles files(a.model);
    engine = muse_glimmer::HipEngine::Open(files, options);
  } else {
    const auto tiny = muse_glimmer::testing::ReadTinyModel(a.tiny);
    engine = muse_glimmer::HipEngine::Open(
        muse_glimmer::testing::TinyPlan(tiny), options);
  }
  const auto& report = engine->load_report();
  std::printf("load: %.2f s total, weights %.2f s (%.2f GB/s), %llu weight "
              "bytes resident\n",
              Seconds(open_start), report.load_seconds,
              report.load_seconds > 0
                  ? double(report.resident_weight_bytes) / report.load_seconds /
                        1e9
                  : 0.0,
              static_cast<unsigned long long>(report.resident_weight_bytes));
  std::printf("device memory: %zu free of %zu before loading, %zu free after "
              "(claim %llu bytes)\n",
              report.device_free_before, report.device_total,
              report.device_free_after,
              static_cast<unsigned long long>(report.claim.total()));
  const auto& t = engine->text();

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
  for (const auto& [c, ids] : inputs) {
    engine->Reset();
    muse_glimmer::TapOutput taps;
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
    if (!layers.empty()) {
      std::vector<float> stacked;
      for (const auto& layer : taps.layers)
        stacked.insert(stacked.end(), layer.values.begin(), layer.values.end());
      writer.Floats("taps." + c, {layers.size(), taps.rows, t.hidden},
                    stacked);
    }
    start = Clock::now();
    std::vector<std::int32_t> greedy;
    for (std::size_t i = 0; i < a.greedy; ++i) {
      const std::int32_t next = nm::ArgmaxLowest(last);
      greedy.push_back(next);
      if (i + 1 == a.greedy || engine->Length() == engine->ContextLimit())
        break;
      engine->Append(std::span(&next, 1), {}, nullptr);
      last = engine->LastLogits();
    }
    engine->Synchronize();
    const double decode = Seconds(start);
    if (a.greedy)
      writer.Ints("greedy." + c, {greedy.size()}, greedy);
    std::printf("case %s: %zu tokens prefill %.3f s (%.1f tok/s); %zu greedy "
                "in %.3f s (%.2f tok/s)\n",
                c.c_str(), ids.size(), prefill, double(ids.size()) / prefill,
                greedy.size(), decode,
                greedy.size() > 1 ? double(greedy.size() - 1) / decode : 0.0);
  }
  writer.Metadata("producer", "muse_glimmer_probe");
  writer.Metadata("context", std::to_string(engine->ContextLimit()));
  writer.Metadata("prefill_chunk_rows", std::to_string(engine->chunk_rows()));
  writer.Write(a.out);
  std::cout << "wrote " << a.out.string() << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Main(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer_probe: " << error.what() << "\n";
    return 1;
  }
}
