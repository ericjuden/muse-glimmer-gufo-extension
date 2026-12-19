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
#include "tower_hook.hpp"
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
      : inner_(ReadProcessorConfig(files),
               v::GeometryFromConfig(files.config()), [&files] {
                 return std::make_unique<v::DeviceVisionEncoder>(
                     v::RecordsFromModel(files),
                     v::GeometryFromConfig(files.config()));
               }) {}

  Prompt Prepare(const gufo::ext::ChatRequest& request,
                 std::span<const std::int32_t> rendered,
                 std::size_t context) const override {
    return inner_.Prepare(request, rendered, context);
  }

private:
  v::TowerImageHook inner_;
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
