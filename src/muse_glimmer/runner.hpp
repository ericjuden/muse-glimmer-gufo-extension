// Own work (MIT); structure follows mecattaf/hy-memory-gufo-extension 8f420cae
// (src/hymemory/runner.hpp, Apache-2.0, same author).
#pragma once

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace muse_glimmer {

// TextProvider::create. Returns null and sets `*error` on any refusal: an
// unsupported option, a context out of range, a build without the HIP engine,
// or a device that cannot hold the model.
std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error);

// The quantized GGUF model (provider muse_glimmer_gguf, release 0.3.0): the
// main file and its components are resolved from --model and the options
// --muse-dflash, --muse-mmproj, --muse-tokenizer and --muse-draft-max.
std::shared_ptr<gufo::ext::TextModelRunner> CreateGgufRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error);

}  // namespace muse_glimmer
