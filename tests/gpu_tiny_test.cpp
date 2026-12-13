// muse_glimmer.gpu.tiny (own work, MIT): the HIP engine on the tiny random
// Muse-Glimmer of tests/fixtures/tiny against its FP32 and bf16 torch
// captures. Written and compiled in the code round; it runs only on a gfx1151
// device (labels gpu, RESOURCE_LOCK muse_glimmer_gpu).
//
// Gates (written before any result):
//  G1 every tap layer and the logits of every case: relative L2 of the device
//     against capture_fp32 <= 2 x that of the torch bf16 capture (+1e-6).
//  G2 one token at a time and chunks of 5 pass G1 as well (the mutual
//     difference to the full append is printed).
//  G3 truncate then re-append equals a fresh run bit for bit; LastLogits
//     throws between the truncate and the next append.
//  G4 two full runs are bit-identical.
//  G5 HeadReadout of the last layer's taps: the top-1 id of every row equals
//     the logits' argmax and every returned probability is within 1e-5 of the
//     host softmax of AllLogits.
//  G6 an embedding override at index j leaves every tap row before j
//     bit-identical and changes row j.
//  G7 device softcap, silu and sigmoid over all BF16 inputs equal the torch
//     tables up to one-ulp libm differences (at most 64 each).
// Greedy ids against the captures are printed, not gated (random weights
// have near ties). Exit 77 when the tiny fixture is not in the tree.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/hip/engine_hip.hpp"
#include "muse_glimmer/hip/native_ops.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "tests/support/capture_io.hpp"
#include "tests/support/tiny_model.hpp"

namespace {
namespace fs = std::filesystem;
namespace nm = muse_glimmer::numerics;
using muse_glimmer::AppendOptions;
using muse_glimmer::EmbeddingOverride;
using muse_glimmer::HipEngine;
using muse_glimmer::TapOutput;
using muse_glimmer::TapRows;
using muse_glimmer::testing::RelativeL2;
using muse_glimmer::testing::Safetensors;

int failures = 0;
void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    ++failures;
  }
}

struct Run {
  std::vector<std::vector<float>> taps;  // [layer][rows x hidden]
  std::vector<float> logits;             // rows x vocab
};

AppendOptions AllTaps(std::size_t layers, TapRows rows = TapRows::kAll) {
  AppendOptions options;
  options.taps.layer_mask = (std::uint64_t{1} << layers) - 1;
  options.taps.rows = rows;
  return options;
}

Run Full(HipEngine& engine, std::span<const std::int32_t> ids) {
  const auto layers = engine.text().layers;
  engine.Reset();
  TapOutput taps;
  engine.Append(ids, AllTaps(layers), &taps);
  Run run;
  for (auto& layer : taps.layers)
    run.taps.push_back(std::move(layer.values));
  run.logits = engine.AllLogits();
  return run;
}

// Appends in pieces of `step`, collecting every row's taps and logits.
Run Pieces(HipEngine& engine, std::span<const std::int32_t> ids,
           std::size_t step) {
  const auto& t = engine.text();
  engine.Reset();
  Run run;
  run.taps.assign(t.layers, {});
  for (std::size_t begin = 0; begin < ids.size(); begin += step) {
    const auto n = std::min(step, ids.size() - begin);
    TapOutput taps;
    engine.Append(ids.subspan(begin, n), AllTaps(t.layers), &taps);
    for (std::size_t l = 0; l < t.layers; ++l)
      run.taps[l].insert(run.taps[l].end(), taps.layers[l].values.begin(),
                         taps.layers[l].values.end());
    const auto logits = engine.AllLogits();
    run.logits.insert(run.logits.end(), logits.begin(), logits.end());
  }
  return run;
}

// Reference taps [L or L+1][T][H]; with L+1 entries the first is the
// embedding output (hidden_states[0]) and tap l is entry l + 1.
std::vector<float> ReferenceTap(const Safetensors& file,
                                const std::string& name, std::size_t layer,
                                std::size_t layers, std::size_t rows,
                                std::size_t hidden) {
  const auto values = file.Floats(name);
  const auto& shape = file.Shape(name);
  if (shape.size() != 3 || shape[1] != rows || shape[2] != hidden ||
      (shape[0] != layers && shape[0] != layers + 1))
    throw std::runtime_error(name + ": unexpected shape");
  const auto index = shape[0] == layers + 1 ? layer + 1 : layer;
  const auto* begin = values.data() + index * rows * hidden;
  return {begin, begin + rows * hidden};
}

// G1 for one run: returns false when any layer or the logits fail.
bool Gate(const std::string& label, const Run& run, const Safetensors& fp32,
          const Safetensors& bf16, const std::string& c, std::size_t layers,
          std::size_t rows, std::size_t hidden, std::size_t vocab) {
  bool ok = true;
  const auto check = [&](const std::string& what, const std::vector<float>& dev,
                         const std::vector<float>& ref32,
                         const std::vector<float>& ref16) {
    if (dev.size() != ref32.size() || ref16.size() != ref32.size())
      throw std::runtime_error(what + ": size mismatch");
    const double device = RelativeL2(dev.data(), ref32.data(), dev.size());
    const double torch = RelativeL2(ref16.data(), ref32.data(), dev.size());
    const bool pass = device <= 2.0 * torch + 1e-6;
    std::printf("  %-10s %-8s %-10s device %.3e torch-bf16 %.3e %s\n",
                label.c_str(), c.c_str(), what.c_str(), device, torch,
                pass ? "ok" : "FAIL");
    ok = ok && pass;
  };
  for (std::size_t l = 0; l < layers; ++l)
    check("tap " + std::to_string(l), run.taps[l],
          ReferenceTap(fp32, "taps." + c, l, layers, rows, hidden),
          ReferenceTap(bf16, "taps." + c, l, layers, rows, hidden));
  auto ref32 = fp32.Floats("logits." + c);
  auto ref16 = bf16.Floats("logits." + c);
  if (ref32.size() != rows * vocab)
    throw std::runtime_error("logits." + c + ": unexpected size");
  check("logits", run.logits, ref32, ref16);
  return ok;
}

double MaxRelative(const Run& a, const Run& b) {
  double worst = RelativeL2(a.logits.data(), b.logits.data(), a.logits.size());
  for (std::size_t l = 0; l < a.taps.size(); ++l)
    worst = std::max(worst, RelativeL2(a.taps[l].data(), b.taps[l].data(),
                                       a.taps[l].size()));
  return worst;
}

bool Same(const Run& a, const Run& b) {
  return a.logits == b.logits && a.taps == b.taps;
}

std::vector<std::int32_t> Greedy(HipEngine& engine,
                                 std::span<const std::int32_t> prompt,
                                 std::size_t count) {
  engine.Reset();
  engine.Append(prompt, {}, nullptr);
  std::vector<std::int32_t> out;
  for (std::size_t i = 0; i < count && engine.Length() < engine.ContextLimit();
       ++i) {
    const auto logits = engine.LastLogits();
    const auto next = nm::ArgmaxLowest(logits);
    out.push_back(next);
    if (engine.Length() + 1 > engine.ContextLimit() || i + 1 == count)
      break;
    const std::int32_t id = next;
    engine.Append(std::span(&id, 1), {}, nullptr);
  }
  return out;
}

void Readout(HipEngine& engine, const Run& run, std::size_t rows) {
  const auto& t = engine.text();
  const auto top = engine.HeadReadout(run.taps[t.layers - 1], rows, 5);
  for (std::size_t r = 0; r < rows; ++r) {
    std::span<const float> logits(run.logits.data() + r * t.vocab, t.vocab);
    const auto best = nm::ArgmaxLowest(logits);
    double maximum = -INFINITY, sum = 0.0;
    for (const float v : logits)
      maximum = std::max(maximum, double(v));
    for (const float v : logits)
      sum += std::exp(double(v) - maximum);
    Expect(!top[r].empty() && top[r][0].id == best,
           "readout top-1 at row " + std::to_string(r));
    for (const auto& entry : top[r]) {
      const double p = std::exp(double(logits[entry.id]) - maximum) / sum;
      Expect(std::abs(p - entry.probability) <= 1e-5,
             "readout probability at row " + std::to_string(r));
    }
  }
}

void Override(HipEngine& engine, std::span<const std::int32_t> ids,
              const Run& full) {
  const auto& t = engine.text();
  const auto j = ids.size() / 2;
  // Any finite row will do; use the first row of tap 0 (a real residual).
  std::vector<float> row(full.taps[0].begin(), full.taps[0].begin() + t.hidden);
  const EmbeddingOverride o{j, row};
  auto options = AllTaps(t.layers);
  options.overrides = std::span(&o, 1);
  engine.Reset();
  TapOutput taps;
  engine.Append(ids, options, &taps);
  for (std::size_t l = 0; l < t.layers; ++l) {
    const auto& a = full.taps[l];
    const auto& b = taps.layers[l].values;
    Expect(std::equal(a.begin(), a.begin() + j * t.hidden, b.begin()),
           "override changed rows before it at layer " + std::to_string(l));
    Expect(!std::equal(a.begin() + j * t.hidden, a.begin() + (j + 1) * t.hidden,
                       b.begin() + j * t.hidden),
           "override did not change its row at layer " + std::to_string(l));
  }
}

void Truncate(HipEngine& engine, std::span<const std::int32_t> ids) {
  const auto& t = engine.text();
  const auto n1 = ids.size() / 2;
  const auto tail = ids.subspan(n1);
  engine.Reset();
  engine.Append(ids.first(n1), {}, nullptr);
  TapOutput fresh_taps;
  engine.Append(tail, AllTaps(t.layers), &fresh_taps);
  const auto fresh_logits = engine.AllLogits();
  engine.Reset();
  engine.Append(ids.first(n1), {}, nullptr);
  std::vector<std::int32_t> junk;
  for (std::size_t i = 0; i < 3; ++i)
    junk.push_back((ids[i] + 7) % static_cast<std::int32_t>(t.vocab));
  engine.Append(junk, {}, nullptr);
  engine.Truncate(n1);
  bool threw = false;
  try {
    (void)engine.LastLogits();
  } catch (const std::logic_error&) {
    threw = true;
  }
  Expect(threw, "LastLogits after Truncate did not throw");
  TapOutput again_taps;
  engine.Append(tail, AllTaps(t.layers), &again_taps);
  Expect(engine.AllLogits() == fresh_logits,
         "truncate and re-append logits differ from a fresh run");
  for (std::size_t l = 0; l < t.layers; ++l)
    Expect(again_taps.layers[l].values == fresh_taps.layers[l].values,
           "truncate and re-append tap " + std::to_string(l) + " differs");
}

// G7: device elementwise functions against the torch tables.
void Tables(const fs::path& fixtures, const muse_glimmer::TextConfig& t) {
  Safetensors tables(fixtures / "engine_tables.safetensors");
  std::vector<nm::Bf16> inputs(65536);
  for (std::uint32_t i = 0; i < 65536; ++i)
    inputs[i] = static_cast<nm::Bf16>(i);
  muse_glimmer::native::DeviceBuffer in, out, out32;
  in.Upload(std::as_bytes(std::span(inputs)));
  out.Resize(65536 * 2);
  out32.Resize(65536 * 4);
  const auto m = static_cast<float>(t.output_multiplier);
  const auto cap = static_cast<float>(t.softcap);
  const auto compare =
      [&](const std::string& name, const std::vector<nm::Bf16>& got,
          const std::function<nm::Bf16(nm::Bf16, float)>& alt) {
        const auto want = tables.Words(name);
        std::size_t exact = 0, explained = 0, unexplained = 0;
        for (std::uint32_t i = 0; i < 65536; ++i) {
          const auto x = static_cast<nm::Bf16>(i);
          if (nm::IsNanBf16(x))
            continue;
          if (got[i] == want[i] ||
              (nm::IsNanBf16(got[i]) && nm::IsNanBf16(want[i])))
            ++exact;
          else if (alt(x, INFINITY) == want[i] ||
                   alt(x, -INFINITY) == want[i] || alt(x, 0.F) == want[i])
            ++explained;
          else
            ++unexplained;
        }
        std::printf("  device %-8s %zu exact, %zu explained, %zu unexplained\n",
                    name.c_str(), exact, explained, unexplained);
        Expect(unexplained == 0 && explained <= 64,
               "device " + name + " differs from the torch table");
      };
  std::vector<nm::Bf16> got(65536);
  muse_glimmer::native::Softcap(in.data(), static_cast<float*>(out32.data()),
                                65536, m, cap, nullptr);
  std::vector<float> widened(65536);
  muse_glimmer::native::Check(
      hipMemcpy(widened.data(), out32.data(), 65536 * 4, hipMemcpyDeviceToHost),
      "read softcap table");
  for (std::size_t i = 0; i < 65536; ++i)
    got[i] = nm::RoundBf16(widened[i]);
  compare("softcap", got, [&](nm::Bf16 x, float dir) {
    const float arg = nm::SoftcapTanhArgument(x, m, cap);
    const float v = tanhf(arg);
    return nm::SoftcapFromTanh(dir == 0.F ? v : std::nextafter(v, dir), cap);
  });
  muse_glimmer::native::SiluTable(in.data(), out.data(), 65536, nullptr);
  muse_glimmer::native::Check(
      hipMemcpy(got.data(), out.data(), 65536 * 2, hipMemcpyDeviceToHost),
      "read silu table");
  compare("silu", got, [](nm::Bf16 x, float dir) {
    const float v = nm::ReadBf16(x);
    const float e = expf(-v);
    return nm::SiluFromExp(v, dir == 0.F ? e : std::nextafter(e, dir));
  });
  muse_glimmer::native::SigmoidTable(in.data(), out.data(), 65536, nullptr);
  muse_glimmer::native::Check(
      hipMemcpy(got.data(), out.data(), 65536 * 2, hipMemcpyDeviceToHost),
      "read sigmoid table");
  compare("sigmoid", got, [](nm::Bf16 x, float dir) {
    const float e = expf(-nm::ReadBf16(x));
    return nm::SigmoidFromExp(dir == 0.F ? e : std::nextafter(e, dir));
  });
}

int Main(const fs::path& fixtures) {
  const auto tiny_dir = fixtures / "tiny";
  if (!fs::exists(tiny_dir / "model" / "config.json") ||
      !fs::exists(tiny_dir / "capture_fp32.safetensors") ||
      !fs::exists(tiny_dir / "capture_bf16.safetensors")) {
    std::cout << "tiny fixture not in this tree (tests/fixtures/tiny); "
                 "skipped\n";
    return 77;
  }
  const auto tiny = muse_glimmer::testing::ReadTinyModel(tiny_dir / "model");
  const auto plan = muse_glimmer::testing::TinyPlan(tiny);
  muse_glimmer::HipEngineOptions options;
  options.context = 64;
  options.keep_all_rows = true;
  options.log = [](std::string_view line) { std::cout << line << "\n"; };
  auto engine = HipEngine::Open(plan, options);
  const auto& t = engine->text();
  Safetensors fp32(tiny_dir / "capture_fp32.safetensors");
  Safetensors bf16(tiny_dir / "capture_bf16.safetensors");
  const auto names = fp32.Names("ids.");
  if (names.empty())
    throw std::runtime_error("capture_fp32 has no ids.<case> tensors");
  for (const auto& name : names) {
    const auto c = name.substr(4);
    const auto ids = fp32.Ints(name);
    std::cout << "case " << c << ": " << ids.size() << " tokens\n";
    const auto full = Full(*engine, ids);
    Expect(Gate("full", full, fp32, bf16, c, t.layers, ids.size(), t.hidden,
                t.vocab),
           "G1 " + c);
    const auto again = Full(*engine, ids);
    Expect(Same(full, again), "G4 two full runs differ for " + c);
    for (const std::size_t step : {1UL, 5UL}) {
      const auto pieces = Pieces(*engine, ids, step);
      Expect(Gate("step" + std::to_string(step), pieces, fp32, bf16, c,
                  t.layers, ids.size(), t.hidden, t.vocab),
             "G2 " + c + " step " + std::to_string(step));
      std::printf("  step%zu vs full: max relative L2 %.3e%s\n", step,
                  MaxRelative(pieces, full),
                  Same(pieces, full) ? " (bit-identical)" : "");
    }
    Truncate(*engine, ids);
    Readout(*engine, full, ids.size());
    Override(*engine, ids, full);
    if (fp32.Has("greedy." + c)) {
      const auto want32 = fp32.Ints("greedy." + c);
      const auto want16 = bf16.Has("greedy." + c) ? bf16.Ints("greedy." + c)
                                                  : std::vector<std::int32_t>{};
      const auto got = Greedy(*engine, ids, want32.size());
      std::size_t same32 = 0, same16 = 0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        same32 += i < want32.size() && got[i] == want32[i];
        same16 += i < want16.size() && got[i] == want16[i];
      }
      std::printf(
          "  greedy %s: %zu/%zu equal to fp32, %zu/%zu to bf16 "
          "(not gated)\n",
          c.c_str(), same32, want32.size(), same16, want16.size());
    }
  }
  Tables(fixtures, t);
  if (failures) {
    std::cout << "muse_glimmer.gpu.tiny FAILED (" << failures << ")\n";
    return 1;
  }
  std::cout << "muse_glimmer.gpu.tiny ok\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument(
          "usage: muse_glimmer_gpu_tiny_test <fixtures>");
    return Main(argv[1]);
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.gpu.tiny: " << error.what() << "\n";
    return 1;
  }
}
