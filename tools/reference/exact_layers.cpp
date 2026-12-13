// SPDX-License-Identifier: MIT
// TEST-ONLY. exact_layers: the exact CPU run of the llama.cpp b11719 graph on a
// real GGUF, one layer at a time, for the bisect of package M6 (docs/QUALITY.md,
// "Bisect of the distance to llama.cpp").
//
// It maps the file read-only (page cache, not process memory), looks up the raw
// embedding row of every token, and for layer 0..N-1 dequantizes that layer
// (about 2.3 GB of FP32 for the 30B model), runs every row of every case
// through it with the FP64-accumulating reference arithmetic of
// src/muse_glimmer/reference.cpp (the graph of docs/MODEL-CONTRACTS.md, "GGUF
// graph"), keeps the residual stream, and frees the layer. The output holds,
// per case, resid.<case> [layers][T][H] F32: the residual after each layer,
// every position, the same layout and meaning as llama.cpp's l_out-<n>
// (tools/reference/llama_capture.cpp --all-layers) and as the device probe's
// taps.<case> with --taps all. Prompts are independent (fresh K/V each).
//
//   exact_layers --gguf FILE (--ids-file CAPTURE.safetensors | --ids-i32 NAME=FILE)
//       --case NAME [--case NAME ...] --out exact.safetensors
//       [--threads N] [--layers N] [--compare CAPTURE.safetensors --tol 1e-5]
//
// --ids-file reads ids.<case> of a capture (q4v1). --layers N stops after N
// layers (a quick test). --compare checks resid.<case> against taps.<case>
// ([layers][T][H], the tiny fixture) and fails above --tol.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "muse_glimmer/reference.hpp"
#include "muse_glimmer/reference_gguf.hpp"
#include "tests/support/capture_io.hpp"

namespace {
namespace fs = std::filesystem;
using namespace muse_glimmer;
using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}
double CpuSeconds() {
  timespec ts{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}

struct Arguments {
  fs::path gguf, ids_file, out, compare;
  std::vector<std::string> cases;
  std::map<std::string, fs::path> id_files;  // --ids-i32 NAME=FILE
  unsigned threads = std::max(1U, std::thread::hardware_concurrency());
  std::size_t layers = 0;  // 0: all
  double tol = 1e-5;
};

Arguments Parse(int argc, char** argv) {
  Arguments a;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 >= argc)
      throw std::invalid_argument("missing value after " + flag);
    const std::string value = argv[++i];
    if (flag == "--gguf")
      a.gguf = value;
    else if (flag == "--ids-file")
      a.ids_file = value;
    else if (flag == "--ids-i32") {
      const auto eq = value.find('=');
      if (eq == std::string::npos)
        throw std::invalid_argument("--ids-i32 wants NAME=FILE");
      a.id_files[value.substr(0, eq)] = value.substr(eq + 1);
    } else if (flag == "--case")
      a.cases.push_back(value);
    else if (flag == "--out")
      a.out = value;
    else if (flag == "--threads")
      a.threads = static_cast<unsigned>(std::stoul(value));
    else if (flag == "--layers")
      a.layers = std::stoull(value);
    else if (flag == "--compare")
      a.compare = value;
    else if (flag == "--tol")
      a.tol = std::stod(value);
    else
      throw std::invalid_argument("unknown flag " + flag);
  }
  if (a.gguf.empty() || a.out.empty() || a.cases.empty())
    throw std::invalid_argument("--gguf, --case and --out are required");
  if (a.ids_file.empty() && a.id_files.empty())
    throw std::invalid_argument("give --ids-file or --ids-i32");
  return a;
}

std::vector<std::int32_t> ReadI32(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open " + path.string());
  std::vector<std::int32_t> ids;
  for (std::int32_t t; in.read(reinterpret_cast<char*>(&t), sizeof t);)
    ids.push_back(t);
  return ids;
}

int Main(int argc, char** argv) {
  const auto a = Parse(argc, argv);
  const unsigned workers = a.threads;
  SetReferenceParallel(
      [workers](std::size_t n,
                const std::function<void(std::size_t, std::size_t)>& body) {
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < workers; ++t)
          pool.emplace_back(body, n * t / workers, n * (t + 1) / workers);
        for (auto& t : pool)
          t.join();
      });
  const auto gguf = GgufFile::OpenMapped(a.gguf);
  const auto config = ReadGgufReferenceConfig(gguf);
  const std::size_t H = config.hidden;
  const std::size_t n_layers =
      a.layers ? std::min(a.layers, config.layers) : config.layers;
  std::printf("%s: %zu layers (running %zu), hidden %zu, threads %u\n",
              a.gguf.filename().string().c_str(), config.layers, n_layers, H,
              a.threads);

  struct Case {
    std::string name;
    std::vector<std::int32_t> ids;
    std::vector<float> x;      // [T][H], the residual stream so far
    std::vector<float> resid;  // [layers][T][H]
  };
  std::vector<Case> cases;
  const auto* embd = gguf.FindTensor("token_embd.weight");
  if (!embd)
    throw std::runtime_error("token_embd.weight missing");
  std::optional<testing::Safetensors> capture;
  if (!a.ids_file.empty())
    capture.emplace(a.ids_file);
  for (const auto& name : a.cases) {
    Case c;
    c.name = name;
    if (const auto it = a.id_files.find(name); it != a.id_files.end())
      c.ids = ReadI32(it->second);
    else if (capture)
      c.ids = capture->Ints("ids." + name);
    else
      throw std::invalid_argument("no ids for case " + name);
    for (const auto id : c.ids) {
      if (id < 0 || static_cast<std::size_t>(id) >= config.vocab)
        throw std::invalid_argument("token id outside the vocabulary");
      const auto raw = gguf.DequantizeRows(*embd, static_cast<std::size_t>(id), 1);
      const auto row = ReferenceEmbedRow(config, raw.data());
      c.x.insert(c.x.end(), row.begin(), row.end());
    }
    c.resid.reserve(n_layers * c.ids.size() * H);
    std::printf("case %s: %zu tokens\n", name.c_str(), c.ids.size());
    cases.push_back(std::move(c));
  }

  const auto start = Clock::now();
  const double cpu_start = CpuSeconds();
  for (std::size_t l = 0; l < n_layers; ++l) {
    const auto layer_start = Clock::now();
    auto weights = LoadGgufLayer(gguf, config, l);
    const double load_s = Seconds(layer_start);
    for (auto& c : cases) {
      RunGgufLayer(config, l, weights, c.ids.size(), c.x.data());
      c.resid.insert(c.resid.end(), c.x.begin(), c.x.end());
    }
    weights = LayerWeights{};  // free the layer before the next one
    std::printf("layer %2zu: dequantize %.1f s, total %.1f s, wall %.0f s, cpu %.0f s\n",
                l, load_s, Seconds(layer_start), Seconds(start),
                CpuSeconds() - cpu_start);
    std::fflush(stdout);
  }

  testing::SafetensorsWriter writer;
  for (const auto& c : cases) {
    const std::uint64_t T = c.ids.size();
    writer.Ints("ids." + c.name, {T}, c.ids);
    writer.Floats("resid." + c.name, {n_layers, T, H}, c.resid);
  }
  writer.Metadata("producer", "exact_layers");
  writer.Metadata("graph", "llama.cpp b11719 muse-glimmer, FP64 accumulation, one layer at a time");
  writer.Metadata("gguf", a.gguf.filename().string());
  writer.Metadata("gguf_bytes", std::to_string(fs::file_size(a.gguf)));
  writer.Metadata("layers", std::to_string(n_layers));
  writer.Metadata("threads", std::to_string(a.threads));
  writer.Metadata("wall_s", std::to_string(Seconds(start)));
  writer.Metadata("cpu_s", std::to_string(CpuSeconds() - cpu_start));
  writer.Write(a.out);
  std::printf("wrote %s\n", a.out.string().c_str());

  if (!a.compare.empty()) {
    const testing::Safetensors reference(a.compare);
    double worst = 0;
    for (const auto& c : cases) {
      const auto taps = reference.Floats("taps." + c.name);
      const std::size_t T = c.ids.size();
      if (taps.size() != n_layers * T * H)
        throw std::runtime_error("taps." + c.name + " has another size");
      for (std::size_t l = 0; l < n_layers; ++l) {
        const double d = testing::RelativeL2(c.resid.data() + l * T * H,
                                             taps.data() + l * T * H, T * H);
        worst = std::max(worst, d);
        std::printf("compare %s layer %zu: rel L2 %.3e\n", c.name.c_str(), l, d);
      }
    }
    std::printf("compare worst %.3e (tolerance %.1e)\n", worst, a.tol);
    if (!(worst <= a.tol))
      return 3;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Main(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "exact_layers: " << error.what() << "\n";
    return 1;
  }
}
