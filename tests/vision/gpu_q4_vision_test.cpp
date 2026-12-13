// muse_glimmer.gpu.q4_vision: gate V-Q, image input for the quantized model.
// Own work (MIT). Written and compiled in the code round; NOT executed.
//
//   muse_glimmer_gpu_q4_vision_test
//     Stage A (needs a GPU, GUFO_MUSE_GLIMMER_MMPROJ = the file or GUFO_MUSE_GLIMMER_GGUF = directory with
//       mmproj-kquant.gguf, GUFO_MUSE_GLIMMER_MODEL = the official BF16
//       checkpoint): the tower fed from the mmproj GGUF encodes the synthetic
//       image (P2's pattern_v1(448), no resize) and the tower fed from the
//       official safetensors encodes the same pixels; the features' relative
//       L2 must be <= 1e-1 (the quantization error of the K-quant projector,
//       reported with the upload time and the host working set). If
//       GUFO_MUSE_GLIMMER_Q4_REFERENCE has `image_features.image` in its
//       capture.safetensors (llama.cpp's features, if Q1 could capture them),
//       the same gate is applied against them.
//     Stage B (needs also GUFO_MUSE_GLIMMER_Q4_REFERENCE = the q4v1 capture
//       directory and the quantized engine): the capture's prompt ids
//       `ids.image` with the mmproj features at its <|patch|> positions as
//       embedding overrides; 16 greedy ids equal to `greedy.image` (llama.cpp
//       CPU, same mmproj), or the first difference at reference margin < 0.5
//       (`greedy_margin.image`, else `margin.image`).
//       The engine is CreateGgufEngine from the provider target.
// Exit 77 (skipped) without a visible GPU or without the environment.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/model_files.hpp"
#include "muse_glimmer/vision/geometry.hpp"
#include "muse_glimmer/vision/image.hpp"
#include "muse_glimmer/vision/image_prompt.hpp"
#include "muse_glimmer/vision/mmproj_gguf.hpp"
#include "muse_glimmer/vision/vision.hpp"
#include "muse_glimmer/vision/weights.hpp"
#include "test_support.hpp"
#include "tiny_fixture.hpp"

#if !defined(MUSE_GLIMMER_Q4_VISION_STAGE_A_ONLY)
#include "muse_glimmer/gguf/gguf_engine.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"
#include "tests/support/muse_files_env.hpp"
#endif

namespace {

namespace fs = std::filesystem;
namespace v = muse_glimmer::vision;
namespace t = muse_glimmer::vision::test;

constexpr int kSkip = 77;
constexpr double kFeatureRelL2 = 1e-1;
constexpr double kMargin = 0.5;

bool HaveGpu() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

double Seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since)
      .count();
}

// P2's tools/reference/synthetic_image.py pattern_v1(size), as in
// gpu_vision_test.cpp.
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

#if defined(MUSE_GLIMMER_Q4_VISION_STAGE_A_ONLY)
// Only for builds with an image switch OFF: the provider (which holds the
// engine and the vision sources) is not linked, so stage B cannot run.
std::unique_ptr<muse_glimmer::Engine> MakeQuantizedEngine(const fs::path&,
                                                          std::uint32_t,
                                                          std::string* error) {
  if (error)
    *error = "stage A only: an image-input switch is OFF in this build";
  return nullptr;
}
#else
// The quantized engine of release 0.3.0 (gguf/gguf_engine.hpp), linked from
// the provider target.
std::unique_ptr<muse_glimmer::Engine> MakeQuantizedEngine(
    const fs::path& main_file, std::uint32_t context, std::string* error) {
  try {
    const auto files = muse_glimmer::OpenGgufFiles(main_file);
    return muse_glimmer::CreateGgufEngine(files, context, error);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}
#endif

int Run() {
  const auto projector = muse_test::MmprojFile();
  const char* model = std::getenv("GUFO_MUSE_GLIMMER_MODEL");
  const char* reference = std::getenv("GUFO_MUSE_GLIMMER_Q4_REFERENCE");
  if (!projector || !model || !*model) {
    std::cout << "skipped: set GUFO_MUSE_GLIMMER_MMPROJ (or "
                 "GUFO_MUSE_GLIMMER_GGUF) and GUFO_MUSE_GLIMMER_MODEL\n";
    return kSkip;
  }
  t::Checker check;
  const auto mmproj =
      v::MmprojFile::Open(*projector);
  const auto& geometry = mmproj->geometry();
  const auto image = PatternV1(448);
  const auto prepared =
      v::PrepareImage(v::RgbView{448, 448, image}, mmproj->ProcessorConfig());

  // ---- stage A: features through the mmproj tower ----
  v::ImageFeatures from_gguf;
  {
    const auto started = std::chrono::steady_clock::now();
    v::MmprojWeightSource source(mmproj);
    v::DeviceVisionEncoder encoder(source, geometry);
    std::cout << "mmproj tower: " << encoder.ResidentBytes()
              << " bytes resident after " << Seconds(started)
              << " s; host working set peak " << source.PeakWorkingBytes()
              << " bytes\n";
    const auto encode_started = std::chrono::steady_clock::now();
    from_gguf = encoder.Encode(prepared);
    std::cout << "encode: " << from_gguf.tokens << " tokens in "
              << Seconds(encode_started) << " s\n";
  }
  check.Expect(from_gguf.tokens == prepared.image_tokens(geometry.merge) &&
                   from_gguf.width == geometry.text_hidden,
               "feature shape");
  {
    muse_glimmer::ModelFiles official(model);
    v::DeviceVisionEncoder encoder(v::RecordsFromModel(official),
                                   v::GeometryFromConfig(official.config()));
    const auto features = encoder.Encode(prepared);
    const auto against_official = t::Compare(from_gguf.rows, features.rows);
    std::cout << "V-Q features vs the official BF16 tower: rel L2 "
              << against_official.relative_l2 << " (gate " << kFeatureRelL2
              << ")\n";
    check.Expect(against_official.relative_l2 <= kFeatureRelL2,
                 "V-Q features close to the official tower");
  }

  // ---- stage B: greedy ids through the quantized engine ----
  if (!reference || !*reference) {
    std::cout << "stage B not run: GUFO_MUSE_GLIMMER_Q4_REFERENCE unset\n";
    return check.Finish("muse_glimmer.gpu.q4_vision (stage A)");
  }
  fs::path capture = reference;
  if (fs::is_directory(capture))
    capture /= "capture.safetensors";
  const auto ref = v::RecordsFromFile(capture);
  try {
    const auto ref_features = v::ReadRecordAsFloat(ref("image_features.image"));
    const auto against_llama = t::Compare(from_gguf.rows, ref_features);
    std::cout << "V-Q features vs llama.cpp's: rel L2 "
              << against_llama.relative_l2 << " (gate " << kFeatureRelL2
              << ")\n";
    check.Expect(against_llama.relative_l2 <= kFeatureRelL2,
                 "V-Q features close to llama.cpp's");
  } catch (const std::out_of_range&) {
    std::cout << "llama.cpp's image features are not in the capture\n";
  }
  // The q4v1 capture may hold no image case (its image run is
  // image_llama.json: 16 ids from llama-server, no prompt ids, no margins).
  // Then stage B cannot run here; V-Q is the served image request compared
  // with that file (docs/QUALITY.md).
  try {
    (void)ref("ids.image");
    (void)ref("greedy.image");
  } catch (const std::out_of_range&) {
    std::cout << "stage B not run: the capture holds no ids.image and "
                 "greedy.image\n";
    return check.Finish("muse_glimmer.gpu.q4_vision (stage A)");
  }
  const auto ids64 = t::ReadInt64(ref("ids.image"));
  const auto greedy = t::ReadInt64(ref("greedy.image"));
  std::vector<float> margins;
  try {
    margins = v::ReadRecordAsFloat(ref("greedy_margin.image"));
  } catch (const std::out_of_range&) {
    margins = v::ReadRecordAsFloat(ref("margin.image"));
  }
  std::vector<std::int32_t> ids(ids64.begin(), ids64.end());
  std::vector<muse_glimmer::EmbeddingOverride> overrides;
  std::size_t row = 0;
  for (std::size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == v::kPatchId) {
      if (row < from_gguf.tokens)
        overrides.push_back(
            {i, std::span<const float>(
                    from_gguf.rows.data() + row * from_gguf.width,
                    from_gguf.width)});
      ++row;
    }
  check.Expect(row == from_gguf.tokens, "patch positions equal image tokens");
  if (row != from_gguf.tokens)
    return check.Finish("muse_glimmer.gpu.q4_vision");

  std::string error;
  auto main_file = muse_test::MainFileVariable();
  if (!main_file) {
    if (const auto directory = muse_test::DirectoryVariable())
      main_file = muse_glimmer::FindMainGguf(*directory);
  }
  if (!main_file) {
    std::cerr << "engine: no muse-glimmer GGUF in GUFO_MUSE_GLIMMER_GGUF_FILE "
                 "or GUFO_MUSE_GLIMMER_GGUF\n";
    return 1;
  }
  auto engine = MakeQuantizedEngine(
      *main_file, static_cast<std::uint32_t>(ids.size() + greedy.size() + 8), &error);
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
    std::cout << "V-Q: " << greedy.size() << " greedy ids identical\n";
    check.Expect(true, "V-Q");
  } else {
    const double margin = first < margins.size() ? margins[first] : 1e9;
    std::cout << "V-Q: first difference at " << first << " (reference margin "
              << margin << ")\n";
    check.Expect(margin < kMargin, "V-Q first difference at a small margin");
  }
  return check.Finish("muse_glimmer.gpu.q4_vision");
}

}  // namespace

int main() {
  if (!HaveGpu()) {
    std::cout << "skipped: no visible GPU\n";
    return kSkip;
  }
  try {
    return Run();
  } catch (const std::exception& e) {
    std::cerr << "muse_glimmer.gpu.q4_vision: " << e.what() << "\n";
    return 1;
  }
}
