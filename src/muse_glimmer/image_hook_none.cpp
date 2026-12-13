// Own work (MIT). The build without vision input: no hook. Package P6
// replaces this file on integration.
#include "image_hook.hpp"

namespace muse_glimmer {

std::shared_ptr<const ImageHook> CreateImageHook(const ModelFiles&, Engine&,
                                                 std::string* error) {
  if (error)
    *error = "Muse-Glimmer image input is not available in this build";
  return nullptr;
}

}  // namespace muse_glimmer
