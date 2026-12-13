// Own work (MIT); see generation.hpp for the donor of the selection order.
#include "generation.hpp"

#include <algorithm>
#include <stdexcept>

namespace muse_glimmer {
namespace s = gufo::sampling;

const char* FinishReasonName(FinishReason reason) {
  switch (reason) {
    case FinishReason::kStop:
      return "stop";
    case FinishReason::kLength:
      return "length";
    case FinishReason::kContext:
      return "context";
    case FinishReason::kCancelled:
      return "cancelled";
  }
  return "unknown";
}

Selection SelectToken(std::span<const float> logits, std::size_t valid_vocab,
                      s::SamplerState& sampler,
                      const std::function<bool(std::int32_t)>& is_stop,
                      bool stop_at_eos) {
  const auto valid = std::min(valid_vocab ? valid_vocab : logits.size(),
                              logits.size());
  if (valid == 0)
    throw std::invalid_argument("Muse-Glimmer selection over no logits");
  const auto head = logits.first(valid);
  const auto finish = [&](std::int32_t token) {
    Selection result;
    result.token = token;
    result.stop = stop_at_eos && is_stop && is_stop(token);
    result.logprobs = s::CollectLogprobs(head, static_cast<s::TokenId>(token),
                                         sampler.config().logprobs);
    return result;
  };
  if (!sampler.config().logprobs && sampler.config().can_use_unmodified_argmax()) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < valid; ++i)
      if (head[i] > head[best])  // strict: the lowest index wins a tie
        best = i;
    if (sampler.CanSelectArgmax(static_cast<s::TokenId>(best)))
      return finish(static_cast<std::int32_t>(best));
  }
  return finish(static_cast<std::int32_t>(sampler.Sample(head)));
}

GenerationResult Generate(Session& session, s::SamplerState& sampler,
                          const GenerationOptions& options,
                          const CancelCheck& cancelled,
                          const std::function<bool(std::int32_t)>& on_token) {
  GenerationResult result;
  const auto is_stop = [&](std::int32_t id) { return session.IsStop(id); };
  while (true) {
    if (result.tokens.size() >= options.max_tokens) {
      result.finish = FinishReason::kLength;
      return result;
    }
    if (cancelled && cancelled()) {
      result.finish = FinishReason::kCancelled;
      return result;
    }
    const auto logits = session.Logits();
    const auto pick = SelectToken(logits, options.valid_vocab, sampler, is_stop,
                                  options.stop_at_eos);
    if (pick.stop) {
      result.finish = FinishReason::kStop;
      return result;
    }
    result.tokens.push_back(pick.token);
    sampler.Accept(static_cast<s::TokenId>(pick.token));
    if (on_token && !on_token(pick.token)) {
      result.finish = FinishReason::kCancelled;
      return result;
    }
    if (result.tokens.size() >= options.max_tokens) {
      result.finish = FinishReason::kLength;
      return result;
    }
    try {
      session.Advance(pick.token, cancelled);
    } catch (const ContextLimitError&) {
      result.finish = FinishReason::kContext;
      return result;
    } catch (const CancelledError&) {
      result.finish = FinishReason::kCancelled;
      return result;
    }
  }
}

}  // namespace muse_glimmer
