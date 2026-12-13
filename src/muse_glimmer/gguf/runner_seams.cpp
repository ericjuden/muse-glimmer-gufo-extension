// Own work (MIT); see runner_seams.hpp. The calls into packages Q2 and Q7 below
// follow the "Seams" section of plans/muse-q4.md. Package Q7 (q4/draft-hip)
// fixed both blocks to the landed headers (OpenGgufFiles, DflashFiles::Open,
// CreateHipDrafter) and compiled them.
#include "muse_glimmer/gguf/runner_seams.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "muse_glimmer/draft/dflash_files.hpp"
#include "muse_glimmer/draft/drafter.hpp"
#include "muse_glimmer/gguf/drafter_source.hpp"
#include "muse_glimmer/gguf/gguf_engine.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"

namespace muse_glimmer::gguf {

std::unique_ptr<Engine> MakeEngine(const Components& components,
                                   std::size_t context, std::string* error) {
  return MakeEngine(components, context, PrefillRoute::kExact, error, nullptr);
}

std::unique_ptr<Engine> MakeEngine(const Components& components,
                                   std::size_t context, PrefillRoute prefill,
                                   std::string* error,
                                   std::uint64_t* fast_bytes) {
  try {
    const auto files = OpenGgufFiles(components.model.path);
    return CreateGgufEngine(files, static_cast<std::uint32_t>(context), prefill,
                            error, fast_bytes);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}

std::unique_ptr<DraftSource> MakeDrafter(const Components& components,
                                         Engine& engine, std::size_t context,
                                         std::uint64_t* state_bytes_per_token,
                                         std::string* error) {
  try {
    auto* host = dynamic_cast<DraftHost*>(&engine);
    if (!host)
      throw std::runtime_error(
          "the GGUF engine does not implement the drafter's DraftHost");
    if (!components.dflash)
      throw std::runtime_error("no drafter file");
    const auto files = DflashFiles::Open(*components.dflash, error);
    if (!files)
      return nullptr;
    const auto taps = files->config().TapLayers();
    if (!std::equal(taps.begin(), taps.end(), std::begin(kDrafterTapLayers),
                    std::end(kDrafterTapLayers)))
      throw std::runtime_error(
          "the drafter's target layers are not the taps 1, 13, 25, 37, 49");
    // The device drafter copies every tensor to the device: `files` (and its
    // mapping) may close when this returns.
    auto drafter =
        CreateHipDrafter(*files, static_cast<std::uint32_t>(context), error);
    if (!drafter)
      return nullptr;
    // blocks x (K and V) x KV heads x head size x binary16, per position
    // (5 x 2 x 8 x 128 x 2 = 20 KiB for the released drafter).
    if (state_bytes_per_token)
      *state_bytes_per_token = std::uint64_t{files->config().blocks} * 2 *
                               files->config().kv_width() * 2;
    return std::make_unique<DrafterSource>(std::move(drafter), host);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}

}  // namespace muse_glimmer::gguf
