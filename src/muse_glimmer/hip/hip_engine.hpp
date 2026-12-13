// The factory seam the runner (package P5, engine_factory.cpp) calls when
// MUSE_GLIMMER_HAVE_HIP_ENGINE is defined. Own work (MIT). HIP-free.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/model_files.hpp"

namespace muse_glimmer {

// Opens the HIP engine on the official checkpoint with a K/V cache of
// `context` positions (0 = kDefaultContext, at most kMaxContext). Returns null
// and sets `error` (when non-null) on any failure; never throws.
std::unique_ptr<Engine> CreateHipEngine(const ModelFiles& files,
                                        std::size_t context,
                                        std::string* error);

}  // namespace muse_glimmer
