// SPDX-License-Identifier: MIT
// What the lens provider borrows from the text provider's packages: the HIP
// engine (P4) and the tokenizer with the chat template (P2). Both are reached
// through __has_include in lens_runtime.cpp, so this branch builds without
// them (the factories then fail with a clear message) and an integrated tree
// picks the real ones up with no edit here.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/lens/lens_service.hpp"
#include "muse_glimmer/model_files.hpp"

namespace muse_glimmer::lens {

// The device engine with a K/V cache of `context` positions. Null and `error`
// set when this build has no HIP engine or the model does not fit. Never a CPU
// engine.
std::unique_ptr<Engine> OpenEngine(const ModelFiles& files, std::size_t context,
                                   std::string* error);

// The model's tokenizer and chat template. Null and `error` set when this
// build has none or the files are unreadable.
std::unique_ptr<TokenCodec> OpenCodec(const std::filesystem::path& model_dir,
                                      std::string* error);

}  // namespace muse_glimmer::lens
