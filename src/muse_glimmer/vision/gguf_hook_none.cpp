// The text-only build of the gguf provider (MUSE_GLIMMER_GGUF_IMAGE_INPUT=OFF):
// no hook. Own work (MIT).
#include "gguf_hook.hpp"

namespace muse_glimmer {

std::shared_ptr<const ImageHook> CreateGgufImageHook(
    const std::filesystem::path&, std::string* error) {
  if (error)
    *error =
        "Muse-Glimmer image input for the quantized model is not "
        "available in this build";
  return nullptr;
}

}  // namespace muse_glimmer
