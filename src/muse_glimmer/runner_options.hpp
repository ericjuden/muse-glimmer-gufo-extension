// Runner options and defaults that need no device. Own work (MIT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/text.hpp>
#include <optional>
#include <stdexcept>
#include <string>

#include "config.hpp"

namespace muse_glimmer {

inline constexpr std::size_t kDefaultContext = 8192;
// The BF16 engine's limit. The GGUF engine takes up to
// gguf_plan::kMaxContext (1048576).
inline constexpr std::size_t kMaxContext = 32768;

// The context the engine is built for. `--muse-ctx` wins, then the host's
// context request (`--context`), else 8192. Zero or more than `max` is an
// error.
inline std::size_t ResolveContext(std::optional<std::int64_t> muse_ctx,
                                  std::uint32_t host_context,
                                  std::size_t max = kMaxContext) {
  std::int64_t value = static_cast<std::int64_t>(kDefaultContext);
  const char* source = "the default";
  if (muse_ctx) {
    value = *muse_ctx;
    source = "--muse-ctx";
  } else if (host_context) {
    value = static_cast<std::int64_t>(host_context);
    source = "the requested context";
  }
  if (value < 1 || value > static_cast<std::int64_t>(max))
    throw std::invalid_argument(
        std::string("Muse-Glimmer context from ") + source + " is " +
        std::to_string(value) + "; it must be between 1 and " +
        std::to_string(max) + " (set --muse-ctx)");
  return static_cast<std::size_t>(value);
}

// generation_config.json: temperature 1.0, top_p 0.95, top_k 64, for every
// thinking mode (the model has no separate thinking defaults).
inline gufo::sampling::TextSamplingDefaults SamplingDefaultsFor(
    const GenerationConfig& generation) {
  gufo::sampling::TextSamplingValues values;
  values.temperature = static_cast<float>(generation.temperature);
  values.top_p = static_cast<float>(generation.top_p);
  values.top_k = static_cast<std::int32_t>(generation.top_k);
  return {values, values, values};
}

}  // namespace muse_glimmer
