// muse_glimmer.gpu.vision*: the device vision tower (vision.hip). Own work
// (MIT). Written and compiled in the code round; first run on the hardware
// round (docs/RECIPES.md, "Vision tests").
//
//   muse_glimmer_gpu_vision_test tiny <tests/fixtures/tiny>
//       Device tower on the tiny random fixture against its FP32 capture.
//       Gate: rel L2 <= max(2 x torch BF16 error, 2e-2) per case.
//   muse_glimmer_gpu_vision_test v2
//       V1 and V2 on the real model and P2's v1 capture
//       (GUFO_MUSE_GLIMMER_MODEL = model directory, GUFO_MUSE_GLIMMER_REFERENCE
//       = capture.safetensors or its directory). V1: our pixel_values of the
//       reference image (P2 pattern_v1(448)) within max abs 2e-2, mean 2e-3.
//       V2: device features from the reference's pixel_values within rel L2
//       5e-2 of image_features.image (and the same from ours, reported).
//   muse_glimmer_gpu_vision_test v3
//       V3 through the text engine: the reference prompt ids.image with the
//       device features at its <|patch|> positions, 16 greedy ids identical to
//       greedy.image, or the first difference where the reference margin is
//       below 0.5. Needs the engine (built with
//       MUSE_GLIMMER_GPU_VISION_ENGINE).
// Exit 77 (skipped) without a visible GPU or without the environment above.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "muse_glimmer/model_files.hpp"
#include "muse_glimmer/vision/geometry.hpp"
#include "muse_glimmer/vision/image.hpp"
#include "muse_glimmer/vision/image_prompt.hpp"
#include "muse_glimmer/vision/vision.hpp"
#include "muse_glimmer/vision/weights.hpp"
#include "test_support.hpp"
#include "tiny_fixture.hpp"

#if defined(MUSE_GLIMMER_GPU_VISION_ENGINE)
#include "muse_glimmer/engine_factory.hpp"
#endif

namespace {

namespace fs = std::filesystem;
namespace v = muse_glimmer::vision;
namespace t = muse_glimmer::vision::test;

constexpr int kSkip = 77;
constexpr double kV1Max = 2e-2;
constexpr double kV1Mean = 2e-3;
constexpr double kV2RelL2 = 5e-2;
constexpr double kV3Margin = 0.5;

bool HaveGpu() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

double Seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since)
      .count();
}

// P2's tools/reference/synthetic_image.py pattern_v1(size), mirrored.
std::vector<std::uint8_t> PatternV1(std::size_t size) {
  std::vector<std::uint8_t> out(size * size * 3);
  const double centre = (static_cast<double>(size) - 1) / 2.0;
  const double radius = static_cast<double>(size) / 4.0;
  for (std::size_t y = 0; y < size; ++y)
    for (std::size_t x = 0; x < size; ++x) {
      auto* p = &out[(y * size + x) * 3];
      p[0] = static_cast<std::uint8_t>(x * 255 / (size - 1));
      p[1] = static_cast<std::uint8_t>(y * 255 / (size - 1));
      p[2] = ((x / 32) + (y / 32)) % 2 == 0 ? 40 : 215;
      const double dx = static_cast<double>(x) - centre;
      const double dy = static_cast<double>(y) - centre;
      const bool disc = dx * dx + dy * dy <= radius * radius;
      const bool line = (x > y ? x - y : y - x) <= 1;
      if (disc)
        p[0] = p[1] = p[2] = 255;
      else if (line)
        p[0] = p[1] = p[2] = 0;
    }
  return out;
}

int Tiny(const fs::path& dir) {
  t::Checker check;
  const auto fixture = t::LoadTinyFixture(dir);
  const auto capture =
      v::RecordsFromFile(dir / "vision_capture_fp32.safetensors");
  const auto low = v::RecordsFromFile(dir / "vision_capture_bf16.safetensors");
  v::DeviceVisionEncoder encoder(
      v::RecordsFromFile(dir / "vision_model.safetensors"), fixture.geometry);
  for (const auto& [name, grid] : fixture.cases) {
    const auto pixels = v::ReadRecordAsFloat(capture("pixel_values." + name));
    const auto [gh, gw] = t::ReadGrid(capture("grid." + name));
    std::vector<float> tower;
    const auto features = encoder.EncodePixels(pixels, gh, gw, &tower);
    const auto want = v::ReadRecordAsFloat(capture("features." + name));
    const auto torch_bf16 = v::ReadRecordAsFloat(low("features." + name));
    const double torch_error = t::Compare(torch_bf16, want).relative_l2;
    const auto device = t::Compare(features.rows, want);
    const auto tower_error =
        t::Compare(tower, v::ReadRecordAsFloat(capture("tower." + name)))
            .relative_l2;
    const double gate = std::max(2 * torch_error, 2e-2);
    std::cout << "tiny " << name << ": device features rel L2 "
              << device.relative_l2 << " (torch bf16 " << torch_error
              << ", gate " << gate << "), tower rel L2 " << tower_error << "\n";
    check.Expect(features.tokens == gh * gw / fixture.geometry.merge_area() &&
                     features.width == fixture.geometry.text_hidden,
                 name + ": feature shape");
    check.Expect(device.relative_l2 <= gate,
                 name + ": device features within gate");
  }
  return check.Finish("muse_glimmer.gpu.vision_tiny");
}

struct Real {
  std::unique_ptr<muse_glimmer::ModelFiles> files;
  v::TensorRecords reference;
};

bool OpenReal(Real& real) {
  const char* model = std::getenv("GUFO_MUSE_GLIMMER_MODEL");
  const char* reference = std::getenv("GUFO_MUSE_GLIMMER_REFERENCE");
  if (!model || !*model || !reference || !*reference) {
    std::cout << "skipped: set GUFO_MUSE_GLIMMER_MODEL and "
                 "GUFO_MUSE_GLIMMER_REFERENCE\n";
    return false;
  }
  fs::path capture = reference;
  if (fs::is_directory(capture))
    capture /= "capture.safetensors";
  real.files = std::make_unique<muse_glimmer::ModelFiles>(model);
  real.reference = v::RecordsFromFile(capture);
  return true;
}

int V2() {
  Real real;
  if (!OpenReal(real))
    return kSkip;
  t::Checker check;
  const auto& ref = real.reference;
  const auto ref_pixels = v::ReadRecordAsFloat(ref("pixel_values.image"));
  const auto [gh, gw] = t::ReadGrid(ref("grid.image"));
  const auto ref_features = v::ReadRecordAsFloat(ref("image_features.image"));

  // V1 on the reference image.
  const auto image = PatternV1(448);
  const auto prepared = v::PrepareImage(v::RgbView{448, 448, image});
  check.Expect(prepared.grid_h == gh && prepared.grid_w == gw, "V1 grid");
  if (prepared.pixel_values.size() == ref_pixels.size()) {
    const auto v1 = t::Compare(prepared.pixel_values, ref_pixels);
    std::cout << "V1: max abs " << v1.max_abs << ", mean abs " << v1.mean_abs
              << "\n";
    check.Expect(v1.max_abs <= kV1Max && v1.mean_abs <= kV1Mean, "V1");
  } else {
    check.Expect(false, "V1 pixel_values size");
  }

  const auto geometry = v::GeometryFromConfig(real.files->config());
  auto started = std::chrono::steady_clock::now();
  v::DeviceVisionEncoder encoder(v::RecordsFromModel(*real.files), geometry);
  std::cout << "upload: " << encoder.ResidentBytes() << " bytes in "
            << Seconds(started) << " s; scratch for " << gh * gw
            << " patches: " << encoder.ScratchBytesFor(gh * gw) << " bytes\n";
  started = std::chrono::steady_clock::now();
  const auto from_reference = encoder.EncodePixels(ref_pixels, gh, gw);
  const double encode_seconds = Seconds(started);
  const auto v2 = t::Compare(from_reference.rows, ref_features);
  std::cout << "V2: rel L2 " << v2.relative_l2 << ", max abs " << v2.max_abs
            << " (" << from_reference.tokens << " tokens in " << encode_seconds
            << " s)\n";
  check.Expect(v2.relative_l2 <= kV2RelL2, "V2 (reference pixel_values)");
  // Optional raw dump of the device features (float32, tokens x width, row
  // major) for the FP32 calibration in tools/calibrate_t5.py.
  if (const char* dump = std::getenv("GUFO_MUSE_GLIMMER_DUMP"); dump && *dump) {
    std::ofstream out(dump, std::ios::binary);
    out.write(reinterpret_cast<const char*>(from_reference.rows.data()),
              static_cast<std::streamsize>(from_reference.rows.size() *
                                           sizeof(float)));
    std::cout << "device features written: " << from_reference.tokens << " x "
              << from_reference.rows.size() / from_reference.tokens
              << " float32\n";
  }
  const auto from_ours = encoder.Encode(prepared);
  const auto ours = t::Compare(from_ours.rows, ref_features);
  std::cout << "V2 end to end (our pixel_values): rel L2 " << ours.relative_l2
            << "\n";
  check.Expect(ours.relative_l2 <= kV2RelL2, "V2 (our pixel_values)");
  return check.Finish("muse_glimmer.gpu.vision");
}

int V3() {
#if !defined(MUSE_GLIMMER_GPU_VISION_ENGINE)
  std::cout << "V3 not run: this build has no text engine "
               "(MUSE_GLIMMER_GPU_VISION_ENGINE is off until P4 and P5 are "
               "integrated)\n";
  return kSkip;
#else
  Real real;
  if (!OpenReal(real))
    return kSkip;
  t::Checker check;
  const auto& ref = real.reference;
  const auto ids64 = t::ReadInt64(ref("ids.image"));
  const auto greedy = t::ReadInt64(ref("greedy.image"));
  const auto margins = v::ReadRecordAsFloat(ref("greedy_margin.image"));
  std::vector<std::int32_t> ids(ids64.begin(), ids64.end());

  const auto image = PatternV1(448);
  const auto prepared = v::PrepareImage(v::RgbView{448, 448, image});
  const auto geometry = v::GeometryFromConfig(real.files->config());
  v::ImageFeatures features;
  {
    v::DeviceVisionEncoder encoder(v::RecordsFromModel(*real.files), geometry);
    features = encoder.Encode(prepared);
  }  // the tower is released before the text engine loads
  std::vector<muse_glimmer::EmbeddingOverride> overrides;
  std::size_t row = 0;
  for (std::size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == v::kPatchId) {
      if (row < features.tokens)
        overrides.push_back({i, std::span<const float>(
                                    features.rows.data() + row * features.width,
                                    features.width)});
      ++row;
    }
  check.Expect(row == features.tokens, "patch positions equal image tokens");
  if (row != features.tokens)
    return check.Finish("muse_glimmer.gpu.vision_v3");

  std::string error;
  auto engine = muse_glimmer::CreateEngine(
      *real.files, ids.size() + greedy.size() + 8, &error);
  if (!engine) {
    std::cerr << "engine: " << error << "\n";
    return 1;
  }
  muse_glimmer::AppendOptions options;
  options.overrides = overrides;
  engine->Append(ids, options, nullptr);
  std::vector<std::int64_t> got;
  for (std::size_t step = 0; step < greedy.size(); ++step) {
    const auto logits = engine->LastLogits();
    const auto best = static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    got.push_back(best);
    const std::int32_t next[] = {best};
    engine->Append(next, {}, nullptr);
  }
  std::size_t first = greedy.size();
  for (std::size_t i = 0; i < greedy.size(); ++i)
    if (got[i] != greedy[i]) {
      first = i;
      break;
    }
  if (first == greedy.size()) {
    std::cout << "V3: 16 greedy ids identical\n";
    check.Expect(true, "V3");
  } else {
    std::cout << "V3: first difference at " << first << " (reference margin "
              << margins[first] << ")\n";
    check.Expect(margins[first] < kV3Margin,
                 "V3 first difference at a small margin");
  }
  return check.Finish("muse_glimmer.gpu.vision_v3");
#endif
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc >= 2 ? argv[1] : "";
  if (!((mode == "tiny" && argc == 3) ||
        ((mode == "v2" || mode == "v3") && argc == 2))) {
    std::cerr << "usage: muse_glimmer_gpu_vision_test tiny "
                 "<tests/fixtures/tiny> | v2 | v3\n";
    return 2;
  }
  if (!HaveGpu()) {
    std::cout << "skipped: no visible GPU\n";
    return kSkip;
  }
  try {
    if (mode == "tiny")
      return Tiny(argv[2]);
    if (mode == "v2")
      return V2();
    return V3();
  } catch (const std::exception& e) {
    std::cerr << "muse_glimmer.gpu.vision " << mode << ": " << e.what() << "\n";
    return 1;
  }
}
