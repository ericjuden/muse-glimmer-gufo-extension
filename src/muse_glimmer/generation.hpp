// Token selection and the generation loop. Own work (MIT). The selection
// order (device-free argmax shortcut, then the host sampler over the valid
// vocabulary, then logprobs) follows mecattaf/hy-memory-gufo-extension
// 8f420cae src/hymemory/runner.cpp (Apache-2.0, same author). Sampling is the
// host's: gufo::sampling::SamplerState.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include <gufo/ext/sampling.hpp>

#include "session.hpp"

namespace muse_glimmer {

struct Selection {
  std::int32_t token = 0;
  bool stop = false;  // a stop id and stop_at_eos: the token is not output
  std::optional<gufo::sampling::TokenLogprobs> logprobs;
};

// Picks the next token from `logits` (full engine vocabulary) over the first
// `valid_vocab` ids. Greedy requests take the lowest-index argmax. `is_stop`
// names the stop ids.
Selection SelectToken(std::span<const float> logits, std::size_t valid_vocab,
                      gufo::sampling::SamplerState& sampler,
                      const std::function<bool(std::int32_t)>& is_stop,
                      bool stop_at_eos);

enum class FinishReason : std::uint8_t {
  kStop,       // a stop id was selected (not part of `tokens`)
  kLength,     // max_tokens reached
  kContext,    // the context is full
  kCancelled,  // cancelled between tokens
};

const char* FinishReasonName(FinishReason reason);

struct GenerationOptions {
  std::size_t max_tokens = 128;
  std::size_t valid_vocab = 0;  // 0: the logits' size
  bool stop_at_eos = true;
};

struct GenerationResult {
  std::vector<std::int32_t> tokens;  // selected tokens, stop id excluded
  FinishReason finish = FinishReason::kLength;
};

// Runs the loop on a prefilled session: select, report, advance. `on_token`
// (may be empty) sees each output token before the next decode; it returns
// false to stop (reported as kCancelled). Cancellation is checked between
// tokens. The last token of a kLength or kStop finish is not advanced, so the
// history ends at the last token the engine computed.
GenerationResult Generate(Session& session,
                          gufo::sampling::SamplerState& sampler,
                          const GenerationOptions& options,
                          const CancelCheck& cancelled,
                          const std::function<bool(std::int32_t)>& on_token);

}  // namespace muse_glimmer
