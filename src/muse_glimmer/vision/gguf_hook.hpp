// Image input for the quantized (GGUF) model: the ImageHook of the gguf
// provider. Own work (MIT). The same CPU preprocessing and device tower as the
// released BF16 path, with the tower's weights read from mmproj-kquant.gguf
// (vision/mmproj_gguf.hpp) and dequantized to BF16 when the first image
// arrives; the features leave the tower after the perception norm and enter the
// engine as Prompt rows (embedding overrides), exactly as in the released path.
//
// Build switch: CMake option MUSE_GLIMMER_GGUF_IMAGE_INPUT (default ON). ON
// compiles gguf_hook.cpp and the vision sources into the HIP provider; OFF
// compiles gguf_hook_none.cpp instead, whose CreateGgufImageHook returns null
// with a clear error, so a text-only build has the same call sites.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "../image_hook.hpp"

namespace muse_glimmer {

// Opens and validates the header of `mmproj` (cheap; no tensor is read) and
// returns a hook that uploads the tower on its first image. Returns null and
// sets `*error` when the file is not the expected projector or the build has
// no GGUF image input.
std::shared_ptr<const ImageHook> CreateGgufImageHook(
    const std::filesystem::path& mmproj, std::string* error);

}  // namespace muse_glimmer
