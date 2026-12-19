// muse_glimmer.image: the CPU image processor against transformers 5.17.0
// goldens (tests/fixtures/vision, made by tools/reference/make_image_goldens.py
// with torch 2.14.1 and torchvision 0.29.1), plus the processor config check
// and the prompt expansion. Own work (MIT).
//
//   muse_glimmer_image_test <tests/fixtures>
//
// Gate per case: pixel_values bit-identical to the reference (SHA-256 of the
// FP32 bytes), or, when they are not, within V1 (max abs <= 2e-2, mean abs <=
// 2e-3) of the reference's resized image; the measured maximum is printed.
#include "muse_glimmer/vision/image.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <gufo/ext/image.hpp>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "muse_glimmer/vision/image_prompt.hpp"
#include "muse_glimmer/vision/tower_hook.hpp"
#include "muse_glimmer/vision/weights.hpp"
#include "test_support.hpp"

namespace {

namespace fs = std::filesystem;
namespace v = muse_glimmer::vision;
namespace t = muse_glimmer::vision::test;
namespace j = gufo::json;

constexpr double kV1Max = 2e-2;
constexpr double kV1Mean = 2e-3;

void SmartResizeTable(const fs::path& dir, t::Checker& check) {
  std::istringstream lines(t::ReadText(dir / "smart_resize.txt"));
  std::string line;
  std::size_t rows = 0, wrong = 0;
  while (std::getline(lines, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream fields(line);
    std::size_t h = 0, w = 0, th = 0, tw = 0;
    fields >> h >> w >> th >> tw;
    const auto got = v::SmartResize(h, w, 28, 4096);
    ++rows;
    if (got.height != th || got.width != tw) {
      if (++wrong <= 5)
        std::cerr << "smart_resize " << h << "x" << w << ": got " << got.height
                  << "x" << got.width << ", want " << th << "x" << tw << "\n";
    }
  }
  std::cout << "smart_resize: " << rows - wrong << "/" << rows
            << " rows equal\n";
  check.Expect(rows > 6000 && wrong == 0, "smart_resize table");
}

void ResizeSweep(const fs::path& dir, t::Checker& check) {
  std::istringstream lines(t::ReadText(dir / "resize_sweep.txt"));
  std::string line;
  std::size_t rows = 0, wrong = 0;
  while (std::getline(lines, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream fields(line);
    std::size_t ih = 0, iw = 0, oh = 0, ow = 0;
    std::uint32_t seed = 0;
    std::string sha;
    fields >> ih >> iw >> oh >> ow >> seed >> sha;
    const auto source = t::Noise(ih, iw, seed);
    const auto resized = v::ResizeLanczos(v::RgbView{iw, ih, source}, oh, ow);
    ++rows;
    if (t::Sha256(resized) != sha && ++wrong <= 5)
      std::cerr << "resize " << ih << "x" << iw << " -> " << oh << "x" << ow
                << " differs\n";
  }
  std::cout << "resize sweep: " << rows - wrong << "/" << rows
            << " bit-identical\n";
  check.Expect(rows == 60 && wrong == 0, "resize sweep");
}

struct Source {
  std::vector<std::uint8_t> encoded;  // empty for procedural cases
  std::size_t width = 0, height = 0;
  std::vector<std::uint8_t> rgb;
};

Source LoadSource(const fs::path& dir, const std::string& spec) {
  Source s;
  if (spec.rfind("png:", 0) == 0) {
    s.encoded = t::ReadBytes(dir / spec.substr(4));
    const auto image = gufo::core::DecodeImage(s.encoded);
    s.width = image.width;
    s.height = image.height;
    s.rgb = image.pixels;
  } else if (spec.rfind("pattern:", 0) == 0) {
    std::size_t h = 0, w = 0;
    long long salt = 0;
    if (std::sscanf(spec.c_str() + 8, "%zu,%zu,%lld", &h, &w, &salt) != 3)
      throw std::runtime_error("bad source " + spec);
    s.height = h;
    s.width = w;
    s.rgb = t::Pattern(h, w, salt);
  } else {
    throw std::runtime_error("bad source " + spec);
  }
  return s;
}

void Cases(const fs::path& dir, const v::ImageProcessorConfig& config,
           t::Checker& check) {
  const auto goldens = j::parse(t::ReadText(dir / "image_goldens.json"));
  const auto& cases = goldens.find("cases")->items();
  check.Expect(cases.size() >= 5, "at least five golden sizes");
  double worst = 0;
  std::size_t exact = 0;
  for (const auto& c : cases) {
    const std::string name = c.member_str("name");
    const auto source = LoadSource(dir, c.member_str("source"));
    const v::RgbView view{source.width, source.height, source.rgb};
    check.Expect(source.height == c.member_size("input_height") &&
                     source.width == c.member_size("input_width"),
                 name + ": decoded size");
    const auto prepared = v::PrepareImage(view, config);
    check.Expect(prepared.target_height == c.member_size("target_height") &&
                     prepared.target_width == c.member_size("target_width"),
                 name + ": target size");
    check.Expect(prepared.grid_h == c.member_size("grid_h") &&
                     prepared.grid_w == c.member_size("grid_w"),
                 name + ": grid");
    check.Expect(prepared.patches() == c.member_size("patches"),
                 name + ": patches");
    check.Expect(prepared.image_tokens() == c.member_size("image_tokens"),
                 name + ": image tokens");
    check.Expect(prepared.patch_dim == 1176 &&
                     prepared.pixel_values.size() == prepared.patches() * 1176,
                 name + ": pixel_values shape");

    const auto resized =
        v::ResizeLanczos(view, prepared.target_height, prepared.target_width);
    const bool resized_exact =
        t::Sha256(resized) == c.member_str("resized_sha256");
    const bool values_exact = t::Sha256Floats(prepared.pixel_values) ==
                              c.member_str("pixel_values_sha256");
    double max_abs = 0, mean_abs = 0;
    if (!values_exact) {
      // Measure against the reference's resized image when it is stored.
      const std::string png = c.member_str("resized_png");
      if (png.empty()) {
        max_abs = 1e9;
      } else {
        const auto want = gufo::core::DecodeImage(t::ReadBytes(dir / png));
        if (want.pixels.size() != resized.size()) {
          max_abs = 1e9;
        } else {
          double sum = 0;
          for (std::size_t i = 0; i < resized.size(); ++i) {
            const double d =
                std::abs(static_cast<double>(resized[i]) - want.pixels[i]) /
                127.5;
            sum += d;
            max_abs = std::max(max_abs, d);
          }
          mean_abs = sum / static_cast<double>(resized.size());
        }
      }
    } else {
      ++exact;
    }
    worst = std::max(worst, max_abs);
    std::cout << "case " << name << " " << source.height << "x" << source.width
              << " -> " << prepared.target_height << "x"
              << prepared.target_width << " grid " << prepared.grid_h << "x"
              << prepared.grid_w << " tokens " << prepared.image_tokens()
              << ": resized " << (resized_exact ? "exact" : "DIFFERS")
              << ", pixel_values " << (values_exact ? "exact" : "DIFFER")
              << ", max abs " << max_abs << ", mean abs " << mean_abs << "\n";
    check.Expect(values_exact || (max_abs <= kV1Max && mean_abs <= kV1Mean),
                 name + ": pixel_values within V1");

    if (!source.encoded.empty()) {
      const auto again = v::PrepareEncodedImage(source.encoded, config);
      check.Expect(again.pixel_values == prepared.pixel_values,
                   name + ": PrepareEncodedImage equals decode + PrepareImage");
    }
  }
  std::cout << "pixel_values: " << exact << "/" << cases.size()
            << " cases bit-identical; V1 measured max abs " << worst << "\n";

  // Full pixel_values of the smallest case, element by element.
  const std::string full = goldens.member_str("full_pixel_values_case");
  for (const auto& c : cases) {
    if (c.member_str("name") != full)
      continue;
    const auto source = LoadSource(dir, c.member_str("source"));
    const auto prepared = v::PrepareImage(
        v::RgbView{source.width, source.height, source.rgb}, config);
    const auto records =
        v::RecordsFromFile(dir / ("pixel_values_" + full + ".safetensors"));
    const auto want = v::ReadRecordAsFloat(records("pixel_values"));
    const auto cmp = t::Compare(prepared.pixel_values, want);
    std::cout << "full pixel_values " << full << ": max abs " << cmp.max_abs
              << "\n";
    check.Expect(cmp.max_abs == 0.0, full + ": full pixel_values identical");
  }
}

std::string Replace(std::string text, const std::string& needle,
                    const std::string& with) {
  const auto at = text.find(needle);
  if (at == std::string::npos)
    throw std::runtime_error("mutation target not found: " + needle);
  // Every mutation targets the image processor, which precedes the video one.
  if (at > text.find("\"video_processor\""))
    throw std::runtime_error("mutation target is not in image_processor: " +
                             needle);
  text.replace(at, needle.size(), with);
  return text;
}

void ProcessorConfig(const fs::path& fixtures, t::Checker& check) {
  const auto text = t::ReadText(fixtures / "processor_config.json");
  v::ImageProcessorConfig config;
  bool accepted = true;
  try {
    config = v::ParseImageProcessorConfig(j::parse(text));
  } catch (const std::exception& e) {
    accepted = false;
    std::cerr << e.what() << "\n";
  }
  check.Expect(accepted, "official processor_config.json accepted");
  check.Expect(config.patch == 14 && config.merge == 2 &&
                   config.temporal_patch == 2 &&
                   config.max_image_tokens == 4096,
               "official processor geometry");
  const std::vector<std::pair<std::string, std::string>> mutations = {
      {"\"resample\": 1", "\"resample\": 3"},
      {"\"patch_size\": 14", "\"patch_size\": 16"},
      {"\"merge_size\": 2", "\"merge_size\": 3"},
      {"\"temporal_patch_size\": 2", "\"temporal_patch_size\": 1"},
      {"\"max_image_tokens\": 4096", "\"max_image_tokens\": 1024"},
      {"\"do_resize\": true", "\"do_resize\": false"},
      {"\"do_convert_rgb\": true", "\"do_convert_rgb\": false"},
      {"\"rescale_factor\": 0.00392156862745098", "\"rescale_factor\": 0.004"},
      {"\"image_mean\": [\n      0.5", "\"image_mean\": [\n      0.48145466"},
      {"\"image_processor_type\": \"MuseGlimmerImageProcessor\"",
       "\"image_processor_type\": \"Qwen2VLImageProcessor\""},
      {"\"do_normalize\": true",
       "\"do_normalize\": true, \"min_pixels\": 3136"},
  };
  for (const auto& [needle, with] : mutations) {
    const auto mutated = Replace(text, needle, with);
    check.ExpectThrows(
        [&] { (void)v::ParseImageProcessorConfig(j::parse(mutated)); },
        "refuses " + with);
  }
  {
    auto mutated = text;
    const auto at = mutated.find("\"MuseGlimmerProcessor\"");
    mutated.replace(at, 22, "\"OtherProcessor\"");
    check.ExpectThrows(
        [&] { (void)v::ParseImageProcessorConfig(j::parse(mutated)); },
        "refuses another processor_class");
  }
}

void Prompt(t::Checker& check) {
  using v::kImageEndId;
  using v::kImageStartId;
  using v::kPatchId;
  const std::vector<std::int32_t> rendered = {1, kPatchId, 2, kPatchId, 3};
  const std::vector<std::size_t> tokens = {2, 3};
  const auto expanded = v::ExpandImagePlaceholders(rendered, tokens);
  const std::vector<std::int32_t> want = {1,
                                          kImageStartId,
                                          kPatchId,
                                          kPatchId,
                                          kImageEndId,
                                          2,
                                          kImageStartId,
                                          kPatchId,
                                          kPatchId,
                                          kPatchId,
                                          kImageEndId,
                                          3};
  check.Expect(expanded.ids == want, "placeholder expansion ids");
  check.Expect(expanded.images.size() == 2 && expanded.images[0].first == 2 &&
                   expanded.images[0].count == 2 &&
                   expanded.images[1].first == 7 &&
                   expanded.images[1].count == 3,
               "placeholder expansion spans");
  const std::vector<std::size_t> one = {2};
  check.ExpectThrows([&] { (void)v::ExpandImagePlaceholders(rendered, one); },
                     "placeholder count mismatch");
  const std::vector<std::size_t> zero = {2, 0};
  check.ExpectThrows([&] { (void)v::ExpandImagePlaceholders(rendered, zero); },
                     "image with no tokens");
  const std::vector<std::int32_t> video = {1, v::kVideoId};
  check.ExpectThrows([&] { (void)v::ExpandImagePlaceholders(video, {}); },
                     "video id");
  const std::vector<std::int32_t> framed = {kImageStartId, kPatchId,
                                            kImageEndId};
  check.ExpectThrows([&] { (void)v::ExpandImagePlaceholders(framed, one); },
                     "pre-framed prompt");

  std::vector<v::ImageFeatures> features(2);
  for (std::size_t i = 0; i < 2; ++i) {
    features[i].tokens = tokens[i];
    features[i].width = 4;
    for (std::size_t r = 0; r < tokens[i] * 4; ++r)
      features[i].rows.push_back(static_cast<float>(100 * i + r));
  }
  // Slice [3, 9): image 0 row 1 at 3, image 1 rows 0 and 1 at 7 and 8.
  const auto overrides = v::OverridesForSlice(expanded, features, 3, 6, 4);
  check.Expect(overrides.size() == 3, "override count in slice");
  if (overrides.size() == 3) {
    check.Expect(overrides[0].index == 0 && overrides[0].row[0] == 4.0F,
                 "override 0 (image 0 row 1)");
    check.Expect(overrides[1].index == 4 && overrides[1].row[0] == 100.0F,
                 "override 1 (image 1 row 0)");
    check.Expect(overrides[2].index == 5 && overrides[2].row[3] == 107.0F,
                 "override 2 (image 1 row 1)");
  }
  const auto all =
      v::OverridesForSlice(expanded, features, 0, expanded.ids.size(), 4);
  check.Expect(all.size() == 5, "overrides over the whole prompt");
  check.ExpectThrows(
      [&] { (void)v::OverridesForSlice(expanded, features, 0, 3, 5); },
      "feature width mismatch");
  check.ExpectThrows(
      [&] { (void)v::OverridesForSlice(expanded, features, 10, 5, 4); },
      "slice outside the prompt");
}

void ImageRequestRecovery(const fs::path& dir, t::Checker& check) {
  // Count tower loads and encodes without allocating any device resources.
  struct Encoder final : v::ImageEncoder {
    explicit Encoder(int& count) : calls(count) {}
    v::ImageFeatures Encode(const v::PreparedImage& image) override {
      ++calls;
      const auto n = image.image_tokens();
      return {n, 1, std::vector<float>(n, 1.F)};
    }
    std::size_t ResidentBytes() const override { return 0; }
    int& calls;
  };
  v::VisionGeometry geometry;
  geometry.full_layer.assign(geometry.layers, false);
  geometry.text_hidden = 1;
  int loads = 0, calls = 0;
  v::TowerImageHook hook({}, geometry, [&] {
    ++loads;
    return std::make_unique<Encoder>(calls);
  });
  using Bytes = std::vector<std::uint8_t>;
  const auto image =
      std::make_shared<const Bytes>(t::ReadBytes(dir / "rgba_64x96.png"));
  const auto n = v::PrepareEncodedImage(*image).image_tokens();
  gufo::ext::ChatRequest request;
  auto& images = request.messages.emplace_back().images;
  images.push_back({0, image});
  const std::vector<std::int32_t> one{1, v::kPatchId, 2};
  const std::vector<std::int32_t> two{1, v::kPatchId, v::kPatchId, 2};
  const auto limit = one.size() + n + 1;
  auto refused = [&](const auto& rendered, std::size_t context) {
    try {
      (void)hook.Prepare(request, rendered, context);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  check.Expect(refused(one, one.size() - 1), "rendered prompt too long");
  check.Expect(refused(one, limit - 1), "expanded image one token over");
  check.Expect(refused(two, 2 * limit), "extra image placeholder");
  images.push_back({0, image});
  check.Expect(refused(two, two.size() + 2 * n + 1),
               "combined images one token over");
  images.pop_back();
  check.Expect(loads == 0 && calls == 0, "rejected requests kept tower cold");

  const auto first = hook.Prepare(request, one, limit);
  check.Expect(first.ids.size() == limit && first.rows.size() == n,
               "image prompt at context limit");
  images.front().bytes = std::make_shared<const Bytes>(Bytes{1, 2, 3});
  check.Expect(refused(one, limit), "invalid image on a warm tower");
  images.front().bytes = image;
  const auto again = hook.Prepare(request, one, limit);
  check.Expect(loads == 1 && calls == 2 && again.ids == first.ids &&
                   again.rows.size() == n,
               "valid request after rejection reuses the same tower");
}

void Refusals(const v::ImageProcessorConfig& config, t::Checker& check) {
  const std::vector<std::uint8_t> junk = {1, 2, 3, 4, 5, 6, 7, 8};
  check.ExpectThrows([&] { (void)v::PrepareEncodedImage(junk, config); },
                     "undecodable bytes");
  const std::vector<std::uint8_t> none;
  check.ExpectThrows(
      [&] { (void)v::PrepareImage(v::RgbView{0, 0, none}, config); },
      "empty image");
  const std::vector<std::uint8_t> short_pixels(5);
  check.ExpectThrows(
      [&] { (void)v::PrepareImage(v::RgbView{2, 2, short_pixels}, config); },
      "pixel buffer too short");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: muse_glimmer_image_test <tests/fixtures>\n";
    return 2;
  }
  try {
    const fs::path fixtures = argv[1];
    const fs::path dir = fixtures / "vision";
    t::Checker check;
    const auto config = v::ParseImageProcessorConfig(
        j::parse(t::ReadText(fixtures / "processor_config.json")));
    SmartResizeTable(dir, check);
    ResizeSweep(dir, check);
    Cases(dir, config, check);
    ProcessorConfig(fixtures, check);
    Prompt(check);
    ImageRequestRecovery(dir, check);
    Refusals(config, check);
    return check.Finish("muse_glimmer.image");
  } catch (const std::exception& e) {
    std::cerr << "muse_glimmer.image: " << e.what() << "\n";
    return 1;
  }
}
