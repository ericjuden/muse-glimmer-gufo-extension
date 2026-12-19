// Image hook. Own work (MIT). The runner hands a chat request that carries
// images to this hook; package P6 provides the implementation (preprocessing
// and the vision tower). Without a hook an image request is refused. The shape
// follows the image prompt context of mecattaf/granite-gufo-extension
// bbb2157d (Apache-2.0): placeholder tokens in the prompt plus FP32 rows that
// replace their embeddings, with a cache identity for prefix reuse.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "model_files.hpp"
#include "session.hpp"

namespace gufo::ext {
struct ChatRequest;
}

namespace muse_glimmer {

class ImageHook {
public:
  virtual ~ImageHook() = default;

  // `rendered` is the tokenized chat prompt with each image's placeholder as
  // the template wrote it. Returns the final prompt: ids with the placeholders
  // expanded to the image token count and one embedding row per image token
  // (FP32, width 6656, ascending index into the returned ids). Throws
  // std::invalid_argument for an image that cannot be used. Check the
  // expanded prompt against the context limit before loading the tower.
  virtual Prompt Prepare(const gufo::ext::ChatRequest& request,
                         std::span<const std::int32_t> rendered,
                         std::size_t context) const = 0;
};

// Package P6 defines this. Returns null (and sets `*error` when non-null)
// when the build has no vision input; the runner then refuses image requests.
// `engine` outlives the hook.
std::shared_ptr<const ImageHook> CreateImageHook(const ModelFiles& files,
                                                 Engine& engine,
                                                 std::string* error);

}  // namespace muse_glimmer
