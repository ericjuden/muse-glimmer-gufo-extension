// Muse-Glimmer image prompts: placeholder expansion and feature rows. Own work
// (MIT).
#include "image_prompt.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace muse_glimmer::vision {

ExpandedIds ExpandImagePlaceholders(
    std::span<const std::int32_t> rendered,
    std::span<const std::size_t> tokens_per_image) {
  std::size_t placeholders = 0;
  for (const auto id : rendered) {
    if (id == kVideoId)
      throw std::invalid_argument("Muse-Glimmer: video input is not supported");
    if (id == kImageStartId || id == kImageEndId)
      throw std::invalid_argument(
          "Muse-Glimmer: the prompt already contains image framing tokens");
    if (id == kPatchId)
      ++placeholders;
  }
  if (placeholders != tokens_per_image.size())
    throw std::invalid_argument(
        "Muse-Glimmer: " + std::to_string(placeholders) +
        " image placeholders in the rendered prompt for " +
        std::to_string(tokens_per_image.size()) + " images");
  ExpandedIds out;
  std::size_t total = rendered.size() + 2 * tokens_per_image.size();
  for (const auto n : tokens_per_image) {
    if (n == 0)
      throw std::invalid_argument("Muse-Glimmer: an image with no tokens");
    total += n - 1;
  }
  out.ids.reserve(total);
  std::size_t image = 0;
  for (const auto id : rendered) {
    if (id != kPatchId) {
      out.ids.push_back(id);
      continue;
    }
    const std::size_t n = tokens_per_image[image++];
    out.ids.push_back(kImageStartId);
    out.images.push_back({out.ids.size(), n});
    out.ids.insert(out.ids.end(), n, kPatchId);
    out.ids.push_back(kImageEndId);
  }
  return out;
}

std::vector<EmbeddingOverride> OverridesForSlice(
    const ExpandedIds& expanded, std::span<const ImageFeatures> features,
    std::size_t begin, std::size_t count, std::size_t width) {
  if (features.size() != expanded.images.size())
    throw std::invalid_argument(
        "Muse-Glimmer: image features do not match the images");
  if (begin > expanded.ids.size() || count > expanded.ids.size() - begin)
    throw std::invalid_argument(
        "Muse-Glimmer: override slice outside the prompt");
  std::vector<EmbeddingOverride> overrides;
  for (std::size_t i = 0; i < features.size(); ++i) {
    const auto& span = expanded.images[i];
    const auto& f = features[i];
    if (f.tokens != span.count || f.width != width ||
        f.rows.size() != f.tokens * width)
      throw std::invalid_argument("Muse-Glimmer: image " + std::to_string(i) +
                                  " has " + std::to_string(f.tokens) +
                                  " feature rows for " +
                                  std::to_string(span.count) + " placeholders");
    const std::size_t lo = std::max(span.first, begin);
    const std::size_t hi = std::min(span.first + span.count, begin + count);
    for (std::size_t p = lo; p < hi; ++p) {
      const std::size_t row = p - span.first;
      overrides.push_back({p - begin, std::span<const float>(
                                          f.rows.data() + row * width, width)});
    }
  }
  return overrides;
}

}  // namespace muse_glimmer::vision
