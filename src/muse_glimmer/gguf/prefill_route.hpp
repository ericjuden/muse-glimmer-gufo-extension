// How the GGUF engine reads a prompt: the exact route (the stored K-quant
// blocks through the vendored FP32 kernels, release 0.3.0) or the fast route
// (each matrix dequantized once per chunk to BF16 and multiplied by
// hipBLASLt). Own work (MIT). HIP-free; CPU-tested by
// muse_glimmer.prefill_fast_cpu. docs/MODEL-CONTRACTS.md, "Fast prefill".
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace muse_glimmer {

enum class PrefillRoute : std::uint8_t {
  // Every row through the exact K-quant kernels: prefilled rows carry the
  // bits of decoded rows (G-inv). The default.
  kExact,
  // Appends of at least fast_min_rows rows in chunks of up to
  // fast_chunk_rows rows: per chunk, each matrix is dequantized once to a
  // BF16 scratch and multiplied against all rows of the chunk (BF16 inputs,
  // FP32 accumulation). Shorter appends and a short final remainder keep the
  // exact route, so decoding, drafted verification and G-inv are untouched.
  kFast,
};

inline constexpr std::string_view PrefillRouteName(PrefillRoute route) {
  return route == PrefillRoute::kFast ? "fast" : "exact";
}

// The provider option --muse-prefill: "exact" (also when absent) or "fast".
inline PrefillRoute ParsePrefillRoute(const std::optional<std::string>& value) {
  if (!value || *value == "exact")
    return PrefillRoute::kExact;
  if (*value == "fast")
    return PrefillRoute::kFast;
  throw std::invalid_argument("--muse-prefill must be exact or fast, not '" +
                              *value + "'");
}

}  // namespace muse_glimmer
