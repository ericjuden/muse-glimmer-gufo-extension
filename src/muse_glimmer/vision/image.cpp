// Muse-Glimmer image preprocessing. See image.hpp for the donor credit.
#include "image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gufo/ext/image.hpp>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace muse_glimmer::vision {
namespace {
namespace j = gufo::json;

[[noreturn]] void Refuse(const std::string& what) {
  throw std::invalid_argument("unsupported Muse-Glimmer processor_config: " +
                              what);
}

// ---- CPython set iteration order for the smart_resize candidates ----------
// The reference builds `set(itertools.product([fh, ch], [fw, cw]))` and takes
// min() over it, so on equal keys the first tuple in the set's slot order
// wins. CPython 3.13 hashes a 2-tuple of small non-negative ints with xxHash
// lanes (Objects/tupleobject.c) and places up to four keys in an 8-slot table
// (Objects/setobject.c: mask 7, LINEAR_PROBES 9 never applies, perturbation
// shift 5). Reimplemented from that behaviour; no CPython code is copied.
std::uint64_t TupleHash(std::uint64_t a, std::uint64_t b) {
  constexpr std::uint64_t kPrime1 = 11400714785074694791ULL;
  constexpr std::uint64_t kPrime2 = 14029467366897019727ULL;
  constexpr std::uint64_t kPrime5 = 2870177450012600261ULL;
  std::uint64_t acc = kPrime5;
  for (const std::uint64_t lane : {a, b}) {
    acc += lane * kPrime2;
    acc = (acc << 31) | (acc >> 33);
    acc *= kPrime1;
  }
  acc += 2 ^ (kPrime5 ^ 3527539ULL);
  if (acc == ~std::uint64_t{0})
    return 1546275796;
  return acc;
}

using Grid = std::pair<std::int64_t, std::int64_t>;

std::vector<Grid> SetOrder(const std::array<Grid, 4>& inserted) {
  struct Slot {
    bool used = false;
    std::uint64_t hash = 0;
    Grid key{};
  };
  std::array<Slot, 8> table{};
  constexpr std::size_t kMask = 7;
  for (const auto& key : inserted) {
    const std::uint64_t hash =
        TupleHash(static_cast<std::uint64_t>(key.first),
                  static_cast<std::uint64_t>(key.second));
    std::size_t i = hash & kMask;
    std::uint64_t perturb = hash;
    while (true) {
      auto& slot = table[i];
      if (!slot.used) {
        slot = {true, hash, key};
        break;
      }
      if (slot.hash == hash && slot.key == key)
        break;  // already present
      perturb >>= 5;
      i = (i * 5 + 1 + perturb) & kMask;
    }
  }
  std::vector<Grid> order;
  for (const auto& slot : table)
    if (slot.used)
      order.push_back(slot.key);
  return order;
}

// ---- torch uint8 antialiased Lanczos-3 -------------------------------------
double Sinc(double x) {
  if (x == 0.0)
    return 1.0;
  x *= 3.14159265358979323846;
  return std::sin(x) / x;
}

double Lanczos3(double x) {
  x = std::abs(x);
  if (x < 3.0)
    return Sinc(x) * Sinc(x / 3.0);
  return 0.0;
}

struct AxisWeights {
  unsigned precision = 0;
  std::vector<std::int64_t> first;  // first input index per output index
  std::vector<std::int64_t> count;  // taps per output index
  std::size_t stride = 0;           // weights per output index
  std::vector<std::int16_t> weights;
};

AxisWeights MakeAxis(std::size_t input, std::size_t output) {
  const double scale = static_cast<double>(input) / static_cast<double>(output);
  constexpr double kInterpHalf = 3.0;  // interp_size 6 * 0.5
  const double support = scale >= 1.0 ? kInterpHalf * scale : kInterpHalf;
  const auto max_taps = static_cast<std::int64_t>(std::ceil(support)) * 2 + 1;
  const double inverse_scale = scale >= 1.0 ? 1.0 / scale : 1.0;
  AxisWeights axis;
  axis.stride = static_cast<std::size_t>(max_taps);
  axis.first.resize(output);
  axis.count.resize(output);
  std::vector<double> weights(output * axis.stride, 0.0);
  double maximum = 0.0;
  for (std::size_t i = 0; i < output; ++i) {
    const double center = scale * (static_cast<double>(i) + 0.5);
    const std::int64_t first = std::max(
        static_cast<std::int64_t>(center - support + 0.5), std::int64_t{0});
    std::int64_t count =
        std::min(static_cast<std::int64_t>(center + support + 0.5),
                 static_cast<std::int64_t>(input)) -
        first;
    count = std::clamp(count, std::int64_t{0}, max_taps);
    double total = 0.0;
    double* w = weights.data() + i * axis.stride;
    for (std::int64_t k = 0; k < count; ++k) {
      w[k] = Lanczos3((static_cast<double>(k + first) - center + 0.5) *
                      inverse_scale);
      total += w[k];
    }
    double row_max = 0.0;
    if (total != 0.0)
      for (std::int64_t k = 0; k < count; ++k) {
        w[k] /= total;
        row_max = std::max(row_max, w[k]);
      }
    maximum = std::max(maximum, row_max);
    axis.first[i] = first;
    axis.count[i] = count;
  }
  unsigned precision = 0;
  for (precision = 0; precision < 22; ++precision) {
    const int next = static_cast<int>(0.5 + maximum * (1 << (precision + 1)));
    if (next >= (1 << 15))
      break;
  }
  axis.precision = precision;
  axis.weights.resize(weights.size());
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const double v = weights[i] * (1 << precision);
    axis.weights[i] = static_cast<std::int16_t>(
        v < 0 ? static_cast<int>(-0.5 + v) : static_cast<int>(0.5 + v));
  }
  if (precision == 0)
    throw std::runtime_error("Muse-Glimmer resize: no coefficient precision");
  return axis;
}

std::uint8_t Round(int sum, unsigned precision) {
  return static_cast<std::uint8_t>(std::clamp(sum >> precision, 0, 255));
}

void CheckView(const RgbView& image) {
  if (!image.width || !image.height ||
      image.width > gufo::core::kMaxImagePixels / image.height ||
      image.pixels.size() != image.width * image.height * 3)
    throw std::invalid_argument(
        "Muse-Glimmer image: invalid or oversized RGB image");
}

}  // namespace

ImageProcessorConfig ParseImageProcessorConfig(const j::Value& processor) {
  if (!processor.is_object())
    Refuse("not an object");
  const auto* image = processor.find("image_processor");
  if (!image || !image->is_object())
    Refuse("missing image_processor");
  const auto* klass = processor.find("processor_class");
  if (!klass || !klass->is_string() || klass->str() != "MuseGlimmerProcessor")
    Refuse("processor_class must be MuseGlimmerProcessor");
  ImageProcessorConfig config;
  std::set<std::string> seen;
  auto get = [&](const std::string& key) -> const j::Value& {
    const auto* value = image->find(key);
    if (!value)
      Refuse("image_processor." + key + " missing");
    seen.insert(key);
    return *value;
  };
  auto boolean = [&](const std::string& key, bool want) {
    const auto& v = get(key);
    if (!v.is_bool() || v.as_bool() != want)
      Refuse("image_processor." + key);
  };
  auto number = [&](const std::string& key, double want) {
    const auto& v = get(key);
    if (!v.is_number() || v.as_double() != want)
      Refuse("image_processor." + key + " expected " + j::Value(want).dump());
  };
  auto triple = [&](const std::string& key, double want) {
    const auto& v = get(key);
    if (!v.is_array() || v.size() != 3)
      Refuse("image_processor." + key);
    for (const auto& item : v.items())
      if (!item.is_number() || item.as_double() != want)
        Refuse("image_processor." + key);
  };
  boolean("do_convert_rgb", true);
  boolean("do_normalize", true);
  boolean("do_rescale", true);
  boolean("do_resize", true);
  triple("image_mean", config.mean);
  triple("image_std", config.std);
  const auto& type = get("image_processor_type");
  if (!type.is_string() || type.str() != "MuseGlimmerImageProcessor")
    Refuse("image_processor.image_processor_type");
  number("max_image_tokens", static_cast<double>(config.max_image_tokens));
  number("merge_size", static_cast<double>(config.merge));
  number("patch_size", static_cast<double>(config.patch));
  // PILImageResampling(1) is LANCZOS; with torchvision >= 0.27 on the CPU the
  // processor really resamples with Lanczos-3 (see MODEL-CONTRACTS).
  number("resample", 1.0);
  number("rescale_factor", config.rescale_factor);
  number("temporal_patch_size", static_cast<double>(config.temporal_patch));
  for (const auto& [key, value] : image->members())
    if (!seen.contains(key))
      Refuse("image_processor has unknown field \"" + key + "\"");
  return config;
}

TargetSize SmartResize(std::size_t height, std::size_t width, std::size_t unit,
                       std::size_t max_tokens) {
  if (!height || !width || !unit || !max_tokens)
    throw std::invalid_argument("Muse-Glimmer smart_resize: zero size");
  double ideal_h = static_cast<double>(height) / static_cast<double>(unit);
  double ideal_w = static_cast<double>(width) / static_cast<double>(unit);
  const double ratio = ideal_h > 0 ? ideal_w / ideal_h : 1.0;
  if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
    ideal_h = std::pow(static_cast<double>(max_tokens) / ratio, 0.5);
    ideal_w = ideal_h * ratio;
  }
  const auto fh = static_cast<std::int64_t>(std::floor(ideal_h));
  const auto ch = static_cast<std::int64_t>(std::ceil(ideal_h));
  const auto fw = static_cast<std::int64_t>(std::floor(ideal_w));
  const auto cw = static_cast<std::int64_t>(std::ceil(ideal_w));
  const auto order =
      SetOrder({Grid{fh, fw}, Grid{fh, cw}, Grid{ch, fw}, Grid{ch, cw}});
  std::vector<Grid> candidates;
  for (const auto& g : order)
    if (g.first >= 1 && g.second >= 1 &&
        g.first * g.second <= static_cast<std::int64_t>(max_tokens))
      candidates.push_back(g);
  if (candidates.empty())
    candidates.push_back(
        {std::max<std::int64_t>(
             1, static_cast<std::int64_t>(std::nearbyint(ideal_h))),
         std::max<std::int64_t>(
             1, static_cast<std::int64_t>(std::nearbyint(ideal_w)))});
  const double aspect =
      static_cast<double>(height) / static_cast<double>(width);
  Grid best = candidates.front();
  double best_key = std::fabs(static_cast<double>(best.first) /
                                  static_cast<double>(best.second) -
                              aspect);
  for (std::size_t i = 1; i < candidates.size(); ++i) {
    const auto& g = candidates[i];
    const double key = std::fabs(
        static_cast<double>(g.first) / static_cast<double>(g.second) - aspect);
    if (key < best_key) {
      best = g;
      best_key = key;
    }
  }
  return {static_cast<std::size_t>(best.first) * unit,
          static_cast<std::size_t>(best.second) * unit};
}

std::vector<std::uint8_t> ResizeLanczos(const RgbView& image,
                                        std::size_t height, std::size_t width) {
  CheckView(image);
  if (!height || !width || width > gufo::core::kMaxImagePixels / height)
    throw std::invalid_argument("Muse-Glimmer resize: invalid target size");
  std::vector<std::uint8_t> current(image.pixels.begin(), image.pixels.end());
  std::size_t current_w = image.width;
  if (width != image.width) {
    const auto axis = MakeAxis(image.width, width);
    std::vector<std::uint8_t> out(image.height * width * 3);
    const int half = 1 << (axis.precision - 1);
    for (std::size_t y = 0; y < image.height; ++y) {
      const std::uint8_t* row = current.data() + y * current_w * 3;
      for (std::size_t x = 0; x < width; ++x) {
        const std::int16_t* w = axis.weights.data() + x * axis.stride;
        const auto first = static_cast<std::size_t>(axis.first[x]);
        for (std::size_t c = 0; c < 3; ++c) {
          int sum = half;
          for (std::int64_t k = 0; k < axis.count[x]; ++k)
            sum += static_cast<int>(
                       row[(first + static_cast<std::size_t>(k)) * 3 + c]) *
                   w[k];
          out[(y * width + x) * 3 + c] = Round(sum, axis.precision);
        }
      }
    }
    current = std::move(out);
    current_w = width;
  }
  if (height != image.height) {
    const auto axis = MakeAxis(image.height, height);
    std::vector<std::uint8_t> out(height * width * 3);
    const int half = 1 << (axis.precision - 1);
    for (std::size_t y = 0; y < height; ++y) {
      const std::int16_t* w = axis.weights.data() + y * axis.stride;
      const auto first = static_cast<std::size_t>(axis.first[y]);
      for (std::size_t x = 0; x < width; ++x)
        for (std::size_t c = 0; c < 3; ++c) {
          int sum = half;
          for (std::int64_t k = 0; k < axis.count[y]; ++k)
            sum += static_cast<int>(
                       current[((first + static_cast<std::size_t>(k)) * width +
                                x) *
                                   3 +
                               c]) *
                   w[k];
          out[(y * width + x) * 3 + c] = Round(sum, axis.precision);
        }
    }
    current = std::move(out);
  }
  return current;
}

PreparedImage PrepareImage(const RgbView& image,
                           const ImageProcessorConfig& config) {
  CheckView(image);
  const std::size_t unit = config.patch * config.merge;
  const auto target =
      SmartResize(image.height, image.width, unit, config.max_image_tokens);
  const auto resized = ResizeLanczos(image, target.height, target.width);
  PreparedImage out;
  out.source_height = image.height;
  out.source_width = image.width;
  out.target_height = target.height;
  out.target_width = target.width;
  out.grid_h = target.height / config.patch;
  out.grid_w = target.width / config.patch;
  const std::size_t p = config.patch;
  const std::size_t t_count = config.temporal_patch;
  out.patch_dim = 3 * t_count * p * p;
  // The reference fuses rescale into normalisation: FP32 mean and std
  // tensors multiplied by (1 / rescale_factor) in FP32, then (x - m) / s.
  const float inverse_rescale = static_cast<float>(1.0 / config.rescale_factor);
  const float mean = static_cast<float>(config.mean) * inverse_rescale;
  const float stddev = static_cast<float>(config.std) * inverse_rescale;
  std::array<float, 256> table{};
  for (int v = 0; v < 256; ++v)
    table[static_cast<std::size_t>(v)] =
        (static_cast<float>(v) - mean) / stddev;
  out.pixel_values.resize(out.patches() * out.patch_dim);
  for (std::size_t gy = 0; gy < out.grid_h; ++gy)
    for (std::size_t gx = 0; gx < out.grid_w; ++gx) {
      float* row =
          out.pixel_values.data() + (gy * out.grid_w + gx) * out.patch_dim;
      for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t py = 0; py < p; ++py)
          for (std::size_t px = 0; px < p; ++px) {
            const std::size_t y = gy * p + py, x = gx * p + px;
            const float v = table[resized[(y * target.width + x) * 3 + c]];
            for (std::size_t t = 0; t < t_count; ++t)
              row[t * 3 * p * p + c * p * p + py * p + px] = v;
          }
    }
  return out;
}

PreparedImage PrepareEncodedImage(std::span<const std::uint8_t> encoded,
                                  const ImageProcessorConfig& config) {
  const auto decoded = gufo::core::DecodeImage(encoded);
  return PrepareImage(RgbView{decoded.width, decoded.height, decoded.pixels},
                      config);
}

}  // namespace muse_glimmer::vision
