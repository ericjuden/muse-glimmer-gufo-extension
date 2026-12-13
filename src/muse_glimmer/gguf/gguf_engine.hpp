// The seam between the quantized (GGUF) text engine and the rest of the
// extension: the engine factory the runner calls and the DraftHost interface
// the drafter uses. Own work (MIT). HIP-free, so the runner, the drafter and
// the CPU reference compile against it without the device code.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "muse_glimmer/engine.hpp"

namespace muse_glimmer {

struct GgufFiles;  // gguf_files.hpp

using TokenId = std::int32_t;

// What a drafter needs from the target model. The GPU engine implements it
// (GgufEngine), and so does the test-only CPU reference.
class DraftHost {
public:
  virtual ~DraftHost() = default;

  // The rows the target feeds its layer 0 for these ids: the token
  // embedding (dequantized from the stored blocks) after the weightless
  // embedding norm, FP32, ids.size() x hidden, row-major. Throws
  // std::invalid_argument for an id outside the vocabulary.
  virtual std::vector<float> EmbedRows(std::span<const TokenId> ids) = 0;

  // Greedy ids through the target's output.weight for rows that are already
  // normed (the drafter applies its own output norm): argmax over the
  // vocabulary of normed_rows x output.weight^T, lowest id on ties. The
  // target's final norm is NOT applied; the logit scale and the soft-cap are
  // monotonic and skipped. `normed_rows` holds n_rows x hidden floats.
  virtual std::vector<TokenId> HeadArgmax(std::span<const float> normed_rows,
                                          std::size_t n_rows) = 0;
};

// The text engine on the device (HIP, gfx1151) for a validated main GGUF
// (OpenGgufFiles), with a K/V cache of `context` positions (0 = the default
// 8192; at most 32768). The returned engine also implements DraftHost
// (AsDraftHost below). Returns null and sets `error` (when non-null) on any
// failure; never throws. Defined only in the HIP target
// (gguf/hip/gguf_engine_hip.hip); MUSE_GLIMMER_HAVE_GGUF_ENGINE is defined
// where it links.
std::unique_ptr<Engine> CreateGgufEngine(const GgufFiles& files,
                                         std::uint32_t context,
                                         std::string* error);

// The DraftHost side of an engine CreateGgufEngine returned (null for an
// engine that is not a DraftHost).
inline DraftHost* AsDraftHost(Engine* engine) {
  return dynamic_cast<DraftHost*>(engine);
}

}  // namespace muse_glimmer
