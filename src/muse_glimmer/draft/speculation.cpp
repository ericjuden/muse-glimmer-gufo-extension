// Own work (MIT); the accept rule is named in speculation.hpp.
#include "speculation.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

#include "../gguf/draft_options.hpp"

namespace muse_glimmer {
namespace s = gufo::sampling;

Speculator::Speculator(Engine& engine, Drafter* drafter, DraftHost* host,
                       std::vector<std::uint32_t> tap_layers,
                       std::vector<std::int32_t> stop_ids,
                       SpeculationOptions options)
    : engine_(engine),
      drafter_(drafter),
      host_(host),
      tap_layers_(std::move(tap_layers)),
      stop_ids_(std::move(stop_ids)),
      options_(options) {
  options_.prefill_chunk = std::max<std::size_t>(options_.prefill_chunk, 1);
  for (const auto layer : tap_layers_)
    if (layer >= 64)
      throw std::invalid_argument(
          "Speculator: tap layer outside the 64-bit mask");
}

bool Speculator::DraftingEnabled() const {
  return drafter_ != nullptr && host_ != nullptr && options_.draft_max > 0 &&
         !tap_layers_.empty();
}

bool Speculator::IsStop(std::int32_t id) const {
  return std::find(stop_ids_.begin(), stop_ids_.end(), id) != stop_ids_.end();
}

void Speculator::AppendRows(std::span<const std::int32_t> ids,
                            std::span<const EmbeddingOverride> overrides,
                            TapOutput* taps) {
  AppendOptions options;
  options.overrides = overrides;
  if (taps != nullptr) {
    for (const auto layer : tap_layers_)
      options.taps.layer_mask |= std::uint64_t{1} << layer;
    options.taps.rows = TapRows::kAll;
  }
  engine_.Append(ids, options, taps);
}

// Hands rows [first_row, first_row + rows) of the engine's taps to the drafter
// as [row][tap layer][hidden], the layout of Drafter::AppendContext.
void Speculator::FeedDrafter(const TapOutput& taps, std::size_t first_row,
                             std::size_t rows, std::size_t first_position) {
  if (rows == 0)
    return;
  if (taps.layers.size() != tap_layers_.size() ||
      taps.rows < first_row + rows || taps.hidden == 0)
    throw std::runtime_error("Speculator: the engine returned unexpected taps");
  const std::size_t hidden = taps.hidden;
  std::vector<float> features(rows * tap_layers_.size() * hidden);
  for (std::size_t l = 0; l < tap_layers_.size(); ++l) {
    const auto& layer = taps.layers[l];
    if (layer.layer != tap_layers_[l] ||
        layer.values.size() < (first_row + rows) * hidden)
      throw std::runtime_error(
          "Speculator: the engine returned unexpected taps");
    for (std::size_t r = 0; r < rows; ++r)
      std::copy_n(layer.values.begin() + (first_row + r) * hidden, hidden,
                  features.begin() + (r * tap_layers_.size() + l) * hidden);
  }
  drafter_->AppendContext(features, static_cast<std::uint32_t>(first_position));
}

void Speculator::Prefill(const Prompt& prompt, const CancelCheck& cancelled) {
  const auto count = prompt.ids.size();
  if (count == 0)
    throw std::invalid_argument("Muse-Glimmer prompt is empty");
  if (count > engine_.ContextLimit())
    throw ContextLimitError("Muse-Glimmer prompt of " + std::to_string(count) +
                            " tokens does not fit the context of " +
                            std::to_string(engine_.ContextLimit()) + " tokens");
  std::size_t previous = 0;
  bool first = true;
  for (const auto& row : prompt.rows) {
    if (row.index >= count || (!first && row.index <= previous))
      throw std::invalid_argument("Muse-Glimmer prompt rows are out of order");
    first = false;
    previous = row.index;
  }
  engine_.Reset();
  const bool drafting = DraftingEnabled();
  if (drafter_ != nullptr)
    drafter_->Truncate(0);
  std::size_t next_row = 0;
  for (std::size_t at = 0; at < count;) {
    if (cancelled && cancelled())
      throw CancelledError();
    const auto end = std::min(count, at + options_.prefill_chunk);
    std::vector<EmbeddingOverride> overrides;
    while (next_row < prompt.rows.size() && prompt.rows[next_row].index < end) {
      const auto& row = prompt.rows[next_row];
      overrides.push_back({row.index - at, row.row});
      ++next_row;
    }
    TapOutput taps;
    try {
      AppendRows(
          std::span<const std::int32_t>(prompt.ids).subspan(at, end - at),
          overrides, drafting ? &taps : nullptr);
      if (drafting)
        FeedDrafter(taps, 0, end - at, at);
    } catch (...) {
      engine_.Reset();  // the state after a failed append is unknown
      if (drafter_ != nullptr)
        drafter_->Truncate(0);
      throw;
    }
    at = end;
  }
}

GenerationResult Speculator::Generate(
    s::SamplerState& sampler, const GenerationOptions& options,
    const CancelCheck& cancelled,
    const std::function<bool(std::int32_t)>& on_token) {
  GenerationResult result;
  const bool drafting = DraftingEnabled();
  const bool by_score = drafting && drafter_->SetConfidenceVerification(
                                        options_.adaptive, *host_);
  const auto is_stop = [&](std::int32_t id) { return IsStop(id); };
  // A token already selected, output and accepted by the sampler, that the
  // engine has not seen yet (the anchor of the next round).
  std::optional<std::int32_t> carried;
  // Accepted drafts of the last round (options_.adaptive).
  std::optional<std::size_t> last_accepted;
  RoundProfile* const profile = options_.profile;

  while (true) {
    std::int32_t anchor = 0;
    if (carried) {
      anchor = *carried;
      carried.reset();
    } else {
      if (result.tokens.size() >= options.max_tokens) {
        result.finish = FinishReason::kLength;
        return result;
      }
      if (cancelled && cancelled()) {
        result.finish = FinishReason::kCancelled;
        return result;
      }
      const auto logits = engine_.LastLogits();
      const auto pick = SelectToken(logits, options.valid_vocab, sampler,
                                    is_stop, options.stop_at_eos);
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
      anchor = pick.token;
    }

    // The anchor is output; the engine must take it in (Session::Advance).
    const std::size_t position = engine_.Length();
    const std::size_t limit = engine_.ContextLimit();
    if (position >= limit) {
      result.finish = FinishReason::kContext;
      return result;
    }
    if (cancelled && cancelled()) {
      result.finish = FinishReason::kCancelled;
      return result;
    }

    // Draft length: the option, the block, the room and the tokens still wanted
    // (a round outputs at most n + 1 tokens, the anchor is already counted).
    const std::size_t remaining = options.max_tokens - result.tokens.size();
    std::size_t n = 0;
    if (drafting)
      n = std::min({options_.draft_max, drafter_->BlockSize() - 1,
                    limit - position - 1, remaining - 1});
    if (options_.adaptive && !by_score && last_accepted)
      n = std::min(
          n, gguf::AdaptiveDraftLimit(options_.draft_max, *last_accepted));
    // One round: a Propose and one target pass (the verify append, whose
    // rows also give the logits after the last accepted draft).
    if (profile && n > 0)
      profile->BeginRound();
    const std::size_t published_before = result.tokens.size();
    std::vector<std::int32_t> drafts;
    if (n > 0) {
      drafts = drafter_->Propose(anchor, static_cast<std::uint32_t>(position),
                                 static_cast<std::uint32_t>(n), *host_);
      if (drafts.size() > n)
        drafts.resize(n);
      // Never draft past a stop id: nothing after it can be accepted.
      if (options.stop_at_eos)
        for (std::size_t i = 0; i < drafts.size(); ++i)
          if (IsStop(drafts[i])) {
            drafts.resize(i + 1);
            break;
          }
    }

    if (drafts.empty()) {
      if (profile)
        profile->CancelRound();
      ++counters_.steps;
      TapOutput taps;
      const std::int32_t ids[1] = {anchor};
      AppendRows(ids, {}, drafting ? &taps : nullptr);
      if (drafting)
        FeedDrafter(taps, 0, 1, position);
      continue;  // the next token comes from the engine's logits
    }

    // One verification pass over [anchor, d1 .. dn].
    ++counters_.rounds;
    counters_.drafted += drafts.size();
    const std::size_t rows = drafts.size() + 1;
    std::vector<std::int32_t> ids;
    ids.reserve(rows);
    ids.push_back(anchor);
    ids.insert(ids.end(), drafts.begin(), drafts.end());
    TapOutput taps;
    AppendRows(ids, {}, &taps);
    const auto all = engine_.AllLogits();
    if (all.empty() || all.size() % rows != 0)
      throw std::runtime_error(
          "Speculator: the engine did not return one logits row per appended "
          "row");
    const std::size_t vocab = all.size() / rows;

    // Sample-then-match, row by row. Row m holds the logits after ids[m]; its
    // pick is the output token for the position after ids[m] and verifies
    // drafts[m] (the token at ids[m + 1]).
    std::size_t m = 0;
    std::size_t accepted = 0;
    std::optional<FinishReason> finish;
    for (; m < rows; ++m) {
      if (cancelled && cancelled()) {
        finish = FinishReason::kCancelled;
        break;
      }
      const auto pick = SelectToken(
          std::span<const float>(all).subspan(m * vocab, vocab),
          options.valid_vocab, sampler, is_stop, options.stop_at_eos);
      if (pick.stop) {
        finish = FinishReason::kStop;
        break;
      }
      result.tokens.push_back(pick.token);
      sampler.Accept(static_cast<s::TokenId>(pick.token));
      if (on_token && !on_token(pick.token)) {
        finish = FinishReason::kCancelled;
        break;
      }
      if (result.tokens.size() >= options.max_tokens) {
        finish = FinishReason::kLength;
        break;
      }
      if (m < drafts.size() && pick.token == drafts[m]) {
        ++accepted;
        continue;
      }
      carried = pick.token;  // mismatch row, or the bonus row after all drafts
      break;
    }
    counters_.accepted += accepted;
    last_accepted = accepted;

    // Rows 0..m are the positions the undrafted loop would hold now; drop the
    // rest from the target, and give the accepted rows' taps to the drafter.
    const std::size_t kept = std::min(m + 1, rows);
    if (kept < rows)
      engine_.Truncate(position + kept);
    FeedDrafter(taps, 0, kept, position);
    if (profile)
      profile->EndRound(rows, result.tokens.size() - published_before);
    if (finish) {
      result.finish = *finish;
      return result;
    }
  }
}

}  // namespace muse_glimmer
