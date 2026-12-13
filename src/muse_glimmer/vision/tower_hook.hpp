// The image hook shared by both weight sources: CPU preprocessing, the device
// tower (uploaded on the first image request), perception-normed feature rows
// as Prompt rows. Own work (MIT). Internal header: included by
// session_hook.cpp (official safetensors) and gguf_hook.cpp (mmproj GGUF).
// Moved out of session_hook.cpp unchanged in behaviour; only the tower
// construction is injected. The prompt-context shape follows
// mecattaf/granite-gufo-extension bbb2157d (Apache-2.0, same author; MIT here).
#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gufo/ext/text.hpp>

#include "../image_hook.hpp"
#include "geometry.hpp"
#include "image.hpp"
#include "image_prompt.hpp"
#include "vision.hpp"

namespace muse_glimmer::vision {

class TowerImageHook final : public ImageHook {
public:
  using MakeTower = std::function<std::unique_ptr<DeviceVisionEncoder>()>;

  TowerImageHook(ImageProcessorConfig processor, VisionGeometry geometry,
                 MakeTower make_tower)
      : processor_(std::move(processor)),
        geometry_(std::move(geometry)),
        make_tower_(std::move(make_tower)) {
    ValidateGeometry(geometry_);
    if (processor_.patch != geometry_.patch ||
        processor_.merge != geometry_.merge ||
        processor_.temporal_patch != geometry_.temporal_patch)
      throw std::runtime_error(
          "Muse-Glimmer: the image processor and the vision weights disagree "
          "on the patch geometry");
  }

  Prompt Prepare(const gufo::ext::ChatRequest& request,
                 std::span<const std::int32_t> rendered) const override {
    // Images in the order the template renders them: messages in order, each
    // message's images in order (the tokenizer requires ascending offsets).
    std::vector<PreparedImage> images;
    for (const auto& message : request.messages)
      for (const auto& part : message.images) {
        if (!part.bytes || part.bytes->empty())
          throw std::invalid_argument(
              "Muse-Glimmer: an image part has no bytes");
        images.push_back(PrepareEncodedImage(*part.bytes, processor_));
      }
    std::vector<std::size_t> tokens;
    tokens.reserve(images.size());
    for (const auto& image : images)
      tokens.push_back(image.image_tokens(processor_.merge));
    auto expanded = ExpandImagePlaceholders(rendered, tokens);

    Prompt prompt;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!encoder_)
      encoder_ = make_tower_();
    for (std::size_t i = 0; i < images.size(); ++i) {
      const auto features = encoder_->Encode(images[i]);
      const auto& span = expanded.images[i];
      if (features.tokens != span.count ||
          features.width != geometry_.text_hidden ||
          features.rows.size() != features.tokens * features.width)
        throw std::runtime_error(
            "Muse-Glimmer: image features do not match the prompt");
      for (std::size_t t = 0; t < span.count; ++t) {
        const auto* row = features.rows.data() + t * features.width;
        prompt.rows.push_back(PromptRow{
            span.first + t, std::vector<float>(row, row + features.width)});
      }
    }
    prompt.ids = std::move(expanded.ids);
    return prompt;
  }

private:
  ImageProcessorConfig processor_;
  VisionGeometry geometry_;
  MakeTower make_tower_;
  // The tower (about 3.8 GB BF16) is created on the first image request, so
  // text-only use never holds it. One image at a time.
  mutable std::mutex mutex_;
  mutable std::unique_ptr<DeviceVisionEncoder> encoder_;
};

}  // namespace muse_glimmer::vision
