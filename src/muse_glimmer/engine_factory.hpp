// Engine factory. Own work (MIT). The only way the runner obtains an engine:
// the HIP engine in the HIP target, a clear failure otherwise. No CPU engine
// is reachable from here or from any shipped target.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "engine.hpp"
#include "model_files.hpp"

namespace muse_glimmer {

// Creates the device engine for `files` with room for `context` tokens.
// Returns null and sets `*error` when the build has no HIP engine or the
// device cannot hold the model. Never returns a CPU engine.
std::unique_ptr<Engine> CreateEngine(const ModelFiles& files,
                                     std::size_t context, std::string* error);

}  // namespace muse_glimmer
