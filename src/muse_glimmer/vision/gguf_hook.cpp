// Image hook of the gguf provider; see gguf_hook.hpp. Own work (MIT).
#include "gguf_hook.hpp"

#include <exception>
#include <memory>
#include <utility>

#include "mmproj_gguf.hpp"
#include "tower_hook.hpp"
#include "vision.hpp"

namespace muse_glimmer {

std::shared_ptr<const ImageHook> CreateGgufImageHook(
    const std::filesystem::path& mmproj, std::string* error) {
  try {
    namespace v = vision;
    auto file = v::MmprojFile::Open(mmproj);
    return std::make_shared<v::TowerImageHook>(
        file->ProcessorConfig(), file->geometry(), [file] {
          // Dequantized chunk by chunk straight into the tower's buffers; the
          // source (its 32 MiB of host buffers) is gone once the tower is up.
          v::MmprojWeightSource source(file);
          return std::make_unique<v::DeviceVisionEncoder>(source,
                                                          file->geometry());
        });
  } catch (const std::exception& failure) {
    if (error)
      *error = std::string("Muse-Glimmer image input is unavailable: ") +
               failure.what();
    return nullptr;
  }
}

}  // namespace muse_glimmer
