// Muse-Glimmer image input for the session: P5's muse_glimmer::ImageHook
// seam (src/muse_glimmer/image_hook.hpp) implemented with the CPU image
// processor and the device vision tower. Own work (MIT). The prompt-context
// shape (placeholder ids plus FP32 rows) follows
// mecattaf/granite-gufo-extension bbb2157d (Apache-2.0, same author; MIT
// here). Compiled into the HIP provider only when MUSE_GLIMMER_IMAGE_INPUT is
// ON and P5's seam is present (extension.cmake, P6 block); it then replaces
// P5's image_hook_none.cpp.
//
// Status: written; compiled against wp/runner in a local integration build
// (docs/STATUS.md); not executed.
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../image_hook.hpp"
#include "geometry.hpp"
#include "image.hpp"
#include "image_prompt.hpp"
#include "vision.hpp"
#include "weights.hpp"

namespace muse_glimmer {
namespace {

namespace v = vision;

v::ImageProcessorConfig ReadProcessorConfig(const ModelFiles& files) {
  const auto path = files.directory() / "processor_config.json";
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("Muse-Glimmer: cannot read " +
                             path.filename().string());
  const std::string text{std::istreambuf_iterator<char>(input), {}};
  return v::ParseImageProcessorConfig(gufo::json::parse(text));
}

class VisionImageHook final : public ImageHook {
public:
  explicit VisionImageHook(const ModelFiles& files)
      : files_(files),
        processor_(ReadProcessorConfig(files)),
        geometry_(v::GeometryFromConfig(files.config())) {
    v::ValidateGeometry(geometry_);
    if (processor_.patch != geometry_.patch ||
        processor_.merge != geometry_.merge ||
        processor_.temporal_patch != geometry_.temporal_patch)
      throw std::runtime_error(
          "Muse-Glimmer: processor_config.json and config.json disagree on the "
          "patch geometry");
  }

  Prompt Prepare(const gufo::ext::ChatRequest& request,
                 std::span<const std::int32_t> rendered) const override {
    // Images in the order the template renders them: messages in order, each
    // message's images in order (the tokenizer requires ascending offsets).
    std::vector<v::PreparedImage> images;
    for (const auto& message : request.messages)
      for (const auto& part : message.images) {
        if (!part.bytes || part.bytes->empty())
          throw std::invalid_argument(
              "Muse-Glimmer: an image part has no bytes");
        images.push_back(v::PrepareEncodedImage(*part.bytes, processor_));
      }
    std::vector<std::size_t> tokens;
    tokens.reserve(images.size());
    for (const auto& image : images)
      tokens.push_back(image.image_tokens(processor_.merge));
    auto expanded = v::ExpandImagePlaceholders(rendered, tokens);

    Prompt prompt;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!encoder_)
      encoder_ = std::make_unique<v::DeviceVisionEncoder>(
          v::RecordsFromModel(files_), geometry_);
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
  const ModelFiles& files_;
  v::ImageProcessorConfig processor_;
  v::VisionGeometry geometry_;
  // The tower (about 3.8 GB BF16) is uploaded on the first image request, so
  // text-only use never holds it. One image at a time.
  mutable std::mutex mutex_;
  mutable std::unique_ptr<v::DeviceVisionEncoder> encoder_;
};

}  // namespace

std::shared_ptr<const ImageHook> CreateImageHook(const ModelFiles& files,
                                                 Engine&, std::string* error) {
  try {
    return std::make_shared<VisionImageHook>(files);
  } catch (const std::exception& failure) {
    if (error)
      *error = std::string("Muse-Glimmer image input is unavailable: ") +
               failure.what();
    return nullptr;
  }
}

}  // namespace muse_glimmer
