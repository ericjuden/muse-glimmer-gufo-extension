// SPDX-License-Identifier: MIT
// muse_glimmer.gpu.lens_tiny: the device J applier (binary16 J on the GPU,
// FP32 GEMM) on the tiny lens fixture and, when this tree has the HIP text
// engine (package P4), the whole lens service on the device engine. Written
// and compiled in the code round; it runs only on a gfx1151 device (labels
// gpu, RESOURCE_LOCK muse_glimmer_gpu).
//
// Gates (written before any result):
//  D1 the device J applier equals the scalar reference (double accumulation)
//     with relative L2 <= 1e-5 for every source layer and for 1, 3 and 1030
//     rows (1030 spans two GEMM chunks), eager and lazy upload alike.
//  D2 lazy upload copies a layer on first use only (ResidentLayers grows by
//     one per new layer), eager upload has every layer resident; an absent
//     layer is refused.
//  D3 (engine present) the lens service on the device engine and the device
//     applier answers the tiny captures: every probability is in (0, 1] and
//     sorted descending, the model_top id of the last position equals the
//     argmax of the engine's own logits, and the top-1 id of the lens
//     read-out agrees with the CPU reference service on at least half of the
//     cells (the engine is BF16, the reference FP32; the agreement is
//     printed).
//
//   gpu_lens_tiny_test <tiny fixture directory> <lens fixture directory>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "muse_glimmer/lens/lens_device.hpp"
#include "muse_glimmer/lens/lens_file.hpp"
#include "muse_glimmer/lens/lens_reference.hpp"
#include "muse_glimmer/lens/lens_service.hpp"
#include "muse_glimmer/reference.hpp"

#if __has_include("muse_glimmer/hip/engine_hip.hpp") && \
                  __has_include("tests/support/tiny_model.hpp")
#include "muse_glimmer/hip/engine_hip.hpp"
#include "tests/support/tiny_model.hpp"
#define LENS_TINY_HAVE_ENGINE 1
#endif

namespace {
using namespace muse_glimmer;
using namespace muse_glimmer::lens;
namespace fs = std::filesystem;

int failures = 0;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

constexpr std::size_t kD = 48;

double RelL2(const std::vector<float>& a, const std::vector<float>& b) {
  double diff = 0, ref = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    diff += d * d;
    ref += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(diff / ref);
}

std::vector<float> RandomRows(std::size_t count, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0F, 2.0F);
  std::vector<float> rows(count * kD);
  for (float& v : rows)
    v = dist(gen);
  return rows;
}

void DeviceApplier(const fs::path& lens_dir) {
  const LensFile lens =
      LensFile::Open((lens_dir / "lens_dict.pt").string(), kD);
  ReferenceJApplier reference(lens);
  std::string error;
  auto lazy = DeviceJApplier::Create(lens, /*eager=*/false, &error);
  if (!lazy) {
    std::cerr << "FAIL: cannot create the device applier: " << error << "\n";
    ++failures;
    return;
  }
  auto eager = DeviceJApplier::Create(lens, /*eager=*/true, &error);
  Expect(eager != nullptr, "eager device applier: " + error);
  Expect(lazy->ResidentLayers() == 0, "lazy: nothing resident after Create");
  if (eager)
    Expect(eager->ResidentLayers() == 7,
           "eager: every layer resident after Create");
  Expect(lazy->DeviceBytes() >= 7 * kD * kD * 2 + kD * kD * 4,
         "device byte count covers J and the scratch");

  double worst = 0;
  std::size_t resident = 0;
  for (std::uint32_t layer = 0; layer < 7; ++layer) {
    for (const std::size_t count :
         {std::size_t{1}, std::size_t{3}, std::size_t{1030}}) {
      const auto rows =
          RandomRows(count, 100 * layer + static_cast<unsigned>(count));
      std::vector<float> want, got_lazy, got_eager;
      reference.Apply(layer, rows, count, &want);
      lazy->Apply(layer, rows, count, &got_lazy);
      const double d_lazy = RelL2(got_lazy, want);
      worst = std::max(worst, d_lazy);
      Expect(d_lazy <= 1e-5, "D1 lazy layer " + std::to_string(layer) +
                                 " rows " + std::to_string(count) +
                                 ": relative L2 " + std::to_string(d_lazy));
      if (eager) {
        eager->Apply(layer, rows, count, &got_eager);
        const double d_eager = RelL2(got_eager, want);
        worst = std::max(worst, d_eager);
        Expect(d_eager <= 1e-5, "D1 eager layer " + std::to_string(layer) +
                                    " rows " + std::to_string(count) +
                                    ": relative L2 " + std::to_string(d_eager));
        Expect(got_eager == got_lazy, "D1 eager and lazy are bit-identical");
      }
    }
    ++resident;
    Expect(lazy->ResidentLayers() == resident,
           "D2 lazy residency after layer " + std::to_string(layer));
  }
  try {
    std::vector<float> out;
    lazy->Apply(9, RandomRows(1, 1), 1, &out);
    Expect(false, "D2 an absent layer must be refused");
  } catch (const std::exception&) {
  }
  std::cout << "D1 worst relative L2 of the device J product: " << worst
            << " (gate 1e-5), upload " << lazy->UploadSeconds() << " s\n";
}

#if defined(LENS_TINY_HAVE_ENGINE)
class FakeCodec final : public TokenCodec {
public:
  std::vector<std::int32_t> EncodeText(std::string_view) override {
    return {0};
  }
  std::vector<std::int32_t> EncodeChat(const std::vector<ChatText>&,
                                       bool) override {
    return {0};
  }
  std::string TokenText(std::int32_t id) override {
    return "t" + std::to_string(id);
  }
};

void DeviceService(const fs::path& tiny, const fs::path& lens_dir) {
  const auto model = testing::ReadTinyModel(tiny / "model");
  const auto plan = testing::TinyPlan(model);
  HipEngineOptions options;
  options.context = 64;
  options.keep_all_rows = true;
  auto device = HipEngine::Open(plan, options);
  auto cpu = ReferenceEngine::Load(tiny / "model");
  const auto capture = ReadSmallSafetensors(tiny / "capture_fp32.safetensors");
  const LensFile lens =
      LensFile::Open((lens_dir / "lens_dict.pt").string(), kD);
  std::string error;
  auto applier = DeviceJApplier::Create(lens, true, &error);
  if (!applier) {
    std::cerr << "FAIL: device applier: " << error << "\n";
    ++failures;
    return;
  }
  ReferenceJApplier reference(lens);
  FakeCodec codec;
  ServiceConfig config;
  config.model_id = "tiny";
  config.shape.d_model = kD;
  config.shape.vocab = 256;
  config.shape.source_layers = {0, 1, 2, 3, 4, 5, 6};
  config.shape.anchor_layer = 7;
  config.n_prompts = 5;
  LensService on_device(*device, *applier, codec, config);
  LensService on_cpu(*cpu, reference, codec, config);

  std::size_t cells = 0, agree = 0;
  for (const char* name : {"short", "window"}) {
    const auto& ids = capture.at(std::string("ids.") + name).i64;
    std::string tokens = "[";
    for (std::size_t i = 0; i < ids.size(); ++i)
      tokens += (i ? "," : "") + std::to_string(ids[i]);
    tokens += "]";
    const auto request = ParseRequest(gufo::json::parse(
        R"({"tokens":)" + tokens + R"(,"positions":"all","top_k":10})"));
    const Result a = on_device.Run(request);
    const Result b = on_cpu.Run(request);
    Expect(a.readout.size() == b.readout.size() && !a.readout.empty(),
           std::string("D3 ") + name + ": row counts");
    for (std::size_t i = 0; i < std::min(a.readout.size(), b.readout.size());
         ++i) {
      float previous = 2.0F;
      for (const TopItem& t : a.readout[i].top) {
        Expect(t.prob > 0.0F && t.prob <= 1.0F && t.prob <= previous,
               std::string("D3 ") + name + ": probabilities in order");
        previous = t.prob;
      }
      ++cells;
      if (a.readout[i].top[0].id == b.readout[i].top[0].id)
        ++agree;
    }
    // The model's own distribution: top-1 at the last position is the argmax of
    // the engine's logits.
    device->Reset();
    std::vector<std::int32_t> ids32(ids.begin(), ids.end());
    device->Append(ids32, AppendOptions{}, nullptr);
    const auto logits = device->LastLogits();
    const auto argmax = static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    Expect(
        a.model_top.back().top[0].id == argmax,
        std::string("D3 ") + name + ": model_top equals the engine's argmax");
  }
  std::cout << "D3 top-1 agreement device versus CPU reference: " << agree
            << " of " << cells << " cells\n";
  Expect(cells > 0 && agree * 2 >= cells,
         "D3 top-1 agreement at least one half");
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: gpu_lens_tiny_test <tiny dir> <lens fixture dir>\n";
    return 2;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP  no HIP device\n";
    return 77;
  }
  try {
    DeviceApplier(argv[2]);
#if defined(LENS_TINY_HAVE_ENGINE)
    DeviceService(argv[1], argv[2]);
#else
    std::cout << "D3 not built: this tree has no HIP text engine (it is part "
                 "of the integrated tree)\n";
#endif
  } catch (const std::exception& e) {
    std::cerr << "FAIL: unexpected exception: " << e.what() << "\n";
    return 1;
  }
  std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failure"
            << (failures == 1 ? "" : "s") << ")\n";
  return failures ? 1 : 0;
}
