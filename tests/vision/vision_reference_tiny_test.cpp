// muse_glimmer.vision_reference_tiny: the test-only FP32 CPU reference of the
// vision tower, adapter, projection and feature norm against the FP32 torch
// capture of the tiny random fixture (tests/fixtures/tiny/vision_*). Own work
// (MIT).
//
//   muse_glimmer_vision_reference_tiny_test <tests/fixtures/tiny>
//
// Gate: relative L2 <= 1e-5 at every stage of every case. Negative controls:
// with window attention off or the RoPE axes unflipped, the features must
// miss the capture by more than 1e-3 (so the gate can see these mistakes).
// The reference's "+ 1" on the RoPE positions is not a control: RoPE only
// sees position differences, so any constant offset gives the same result
// (checked here too, within the gate).
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "muse_glimmer/vision/plan.hpp"
#include "test_support.hpp"
#include "tiny_fixture.hpp"
#include "vision_reference.hpp"

namespace {

namespace fs = std::filesystem;
namespace v = muse_glimmer::vision;
namespace t = muse_glimmer::vision::test;

constexpr double kGate = 1e-5;
constexpr double kControlFloor = 1e-3;

std::vector<float> Flatten(const std::vector<std::vector<float>>& rows) {
  std::vector<float> out;
  for (const auto& r : rows)
    out.insert(out.end(), r.begin(), r.end());
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: muse_glimmer_vision_reference_tiny_test "
                 "<tests/fixtures/tiny>\n";
    return 2;
  }
  try {
    const fs::path dir = argv[1];
    t::Checker check;
    const auto fixture = t::LoadTinyFixture(dir);
    const auto& g = fixture.geometry;
    const auto records = v::RecordsFromFile(dir / "vision_model.safetensors");
    const auto weights = t::LoadReferenceWeights(records, g);
    const auto capture =
        v::RecordsFromFile(dir / "vision_capture_fp32.safetensors");
    const auto low =
        v::RecordsFromFile(dir / "vision_capture_bf16.safetensors");

    // The weight checks refuse a tensor of the wrong shape.
    {
      auto wrong = g;
      wrong.mlp += 1;
      check.ExpectThrows([&] { (void)t::LoadReferenceWeights(records, wrong); },
                         "weights refused for a wrong geometry");
    }

    double worst = 0;
    for (const auto& [name, grid] : fixture.cases) {
      const auto pixels = v::ReadRecordAsFloat(capture("pixel_values." + name));
      const auto [gh, gw] = t::ReadGrid(capture("grid." + name));
      check.Expect(gh == grid.first && gw == grid.second, name + ": grid");
      const auto trace = t::RunReference(weights, g, pixels, gh, gw);
      const std::vector<std::pair<std::string, std::vector<float>>> stages = {
          {"embeddings", trace.embeddings},  {"ln_pre", trace.ln_pre},
          {"layers", Flatten(trace.layers)}, {"tower", trace.tower},
          {"adapter", trace.adapter},        {"projection", trace.projection},
          {"features", trace.features},
      };
      for (const auto& [stage, values] : stages) {
        const auto want = v::ReadRecordAsFloat(capture(stage + "." + name));
        const auto c = t::Compare(values, want);
        worst = std::max(worst, c.relative_l2);
        std::cout << name << " " << stage << ": rel L2 " << c.relative_l2
                  << ", max abs " << c.max_abs << "\n";
        check.Expect(c.relative_l2 <= kGate,
                     name + " " + stage + " within 1e-5");
      }
      // The BF16 torch run, for the device gate (informational here).
      const auto want = v::ReadRecordAsFloat(capture("features." + name));
      const auto bf16 = v::ReadRecordAsFloat(low("features." + name));
      std::cout << name << " torch bf16 vs fp32 features: rel L2 "
                << t::Compare(bf16, want).relative_l2 << "\n";

      // The ImageEncoder interface returns the same rows.
      v::PreparedImage image;
      image.grid_h = gh;
      image.grid_w = gw;
      image.patch_dim = g.patch_dim();
      image.pixel_values = pixels;
      t::ReferenceImageEncoder encoder(weights, g);
      const auto features = encoder.Encode(image);
      check.Expect(features.tokens == gh * gw / g.merge_area() &&
                       features.width == g.text_hidden &&
                       features.rows == trace.features,
                   name + ": ReferenceImageEncoder rows");
    }
    std::cout << "worst stage rel L2 " << worst << " (gate 1e-5)\n";

    // Negative controls on the case with several windows and a non-square grid.
    const std::string control = "window";
    const auto pixels =
        v::ReadRecordAsFloat(capture("pixel_values." + control));
    const auto [gh, gw] = t::ReadGrid(capture("grid." + control));
    const auto want = v::ReadRecordAsFloat(capture("features." + control));
    const auto plan = v::MakeVisionPlan(g, gh, gw);
    check.Expect(plan.window_bounds.size() > 2,
                 "control case has several windows");
    struct Control {
      const char* what;
      v::PlanOptions options;
    };
    const std::vector<Control> controls = {
        {"window attention off", {.window_attention = false}},
        {"RoPE axes not flipped", {.flip_positions = false}},
    };
    for (const auto& c : controls) {
      const auto trace = t::RunReference(weights, g, pixels, gh, gw, c.options);
      const auto cmp = t::Compare(trace.features, want);
      std::cout << "negative control (" << c.what << "): rel L2 "
                << cmp.relative_l2 << "\n";
      check.Expect(cmp.relative_l2 > kControlFloor,
                   std::string("negative control detected: ") + c.what);
    }
    {
      const auto trace =
          t::RunReference(weights, g, pixels, gh, gw, {.position_offset = 0});
      const auto cmp = t::Compare(trace.features, want);
      std::cout << "RoPE position offset 0 instead of 1: rel L2 "
                << cmp.relative_l2 << " (relative positions only)\n";
      check.Expect(cmp.relative_l2 <= kGate,
                   "RoPE offset does not change the result");
    }
    return check.Finish("muse_glimmer.vision_reference_tiny");
  } catch (const std::exception& e) {
    std::cerr << "muse_glimmer.vision_reference_tiny: " << e.what() << "\n";
    return 1;
  }
}
