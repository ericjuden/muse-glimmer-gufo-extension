// Own work (MIT); see session.hpp for the donor of the structure.
#include "session.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace muse_glimmer {
namespace {

// FNV-1a over the row's bytes; never 0, so a plain token (tag 0) and an
// embedding override never compare equal.
std::uint64_t RowTag(const std::vector<float>& row) {
  std::uint64_t hash = 1469598103934665603ULL;
  const auto* bytes = reinterpret_cast<const unsigned char*>(row.data());
  for (std::size_t i = 0; i < row.size() * sizeof(float); ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash ? hash : 1;
}

}  // namespace

Session::Session(Engine& engine, std::vector<std::int32_t> stop_ids,
                 std::size_t prefill_chunk)
    : engine_(engine),
      stop_ids_(std::move(stop_ids)),
      chunk_(std::max<std::size_t>(prefill_chunk, 1)) {}

bool Session::IsStop(std::int32_t id) const {
  return std::find(stop_ids_.begin(), stop_ids_.end(), id) != stop_ids_.end();
}

void Session::Reset() {
  engine_.Reset();
  history_.clear();
  frontier_ = false;
  if (observer_)
    observer_->OnTruncate(0);
}

namespace {
// The row tag of every prompt position (0 for a plain token).
std::vector<std::uint64_t> PromptTags(const Prompt& prompt) {
  const auto count = prompt.ids.size();
  std::vector<std::uint64_t> tags(count, 0);
  std::size_t previous = 0;
  bool first = true;
  for (const auto& row : prompt.rows) {
    if (row.index >= count || (!first && row.index <= previous))
      throw std::invalid_argument("Muse-Glimmer prompt rows are out of order");
    first = false;
    previous = row.index;
    tags[row.index] = RowTag(row.row);
  }
  return tags;
}
}  // namespace

std::size_t Session::SharedPrefix(const Prompt& prompt) const {
  if (prompt.ids.empty())
    return 0;
  const auto tags = PromptTags(prompt);
  std::size_t common = 0;
  const auto limit = std::min(history_.size(), prompt.ids.size() - 1);
  while (common < limit && history_[common].id == prompt.ids[common] &&
         history_[common].tag == tags[common])
    ++common;
  return common;
}

std::size_t Session::AdoptPrefix(Session& from, std::size_t n,
                                 std::size_t minimum) {
  n = std::min(n, from.history_.size());
  if (observer_) {
    if (!from.observer_)
      return 0;
    n = std::min(n, from.observer_->PrefixRows());
  }
  if (n == 0 || n < minimum || !engine_.CopyPrefix(from.engine_, n))
    return 0;
  if (observer_ && !observer_->CopyPrefix(*from.observer_, n)) {
    Session::Reset();  // the engine took rows the observer did not
    return 0;
  }
  history_.assign(from.history_.begin(),
                  from.history_.begin() + static_cast<long>(n));
  frontier_ = false;
  return n;
}

PrefillStats Session::Prefill(const Prompt& prompt,
                              const CancelCheck& cancelled) {
  const auto count = prompt.ids.size();
  if (count == 0)
    throw std::invalid_argument("Muse-Glimmer prompt is empty");
  if (count > engine_.ContextLimit())
    throw ContextLimitError("Muse-Glimmer prompt of " + std::to_string(count) +
                            " tokens does not fit the context of " +
                            std::to_string(engine_.ContextLimit()) +
                            " tokens (raise --muse-ctx, at most 32768)");
  const auto tags = PromptTags(prompt);

  // Longest shared prefix, capped so the last token is recomputed.
  std::size_t common = 0;
  const auto limit = std::min(history_.size(), count - 1);
  while (common < limit && history_[common].id == prompt.ids[common] &&
         history_[common].tag == tags[common])
    ++common;

  if (common == 0) {
    Session::Reset();
  } else if (common < history_.size()) {
    // Truncate first: if the engine throws, history and engine still agree
    // on what remains.
    engine_.Truncate(common);
    history_.resize(common);
    if (observer_)
      observer_->OnTruncate(common);
  }
  frontier_ = false;

  std::size_t next_row = 0;
  while (next_row < prompt.rows.size() && prompt.rows[next_row].index < common)
    ++next_row;

  PrefillStats stats{common, 0};
  std::size_t at = common;
  while (at < count) {
    if (cancelled && cancelled())
      throw CancelledError();
    auto rows = std::min(count - at, chunk_);
    TapOutput taps;
    if (observer_) {
      taps.device = observer_->BorrowPrefillTaps(engine_, rows);
      if (!rows || rows > std::min(count - at, chunk_))
        throw std::logic_error(
            "Muse-Glimmer: invalid prefill chunk from observer");
    }
    const auto end = at + rows;
    std::vector<EmbeddingOverride> overrides;
    while (next_row < prompt.rows.size() && prompt.rows[next_row].index < end) {
      const auto& row = prompt.rows[next_row];
      overrides.push_back({row.index - at, row.row});
      ++next_row;
    }
    AppendOptions options;
    options.overrides = overrides;
    if (observer_)
      options.taps = {observer_->WantedLayers(), TapRows::kAll};
    try {
      engine_.Append(
          std::span<const std::int32_t>(prompt.ids).subspan(at, end - at),
          options, observer_ ? &taps : nullptr);
      if (observer_)
        observer_->OnRows(at, taps);
    } catch (...) {
      Reset();  // the engine's state after a failed append is unknown
      throw;
    }
    for (std::size_t i = at; i < end; ++i)
      history_.push_back({prompt.ids[i], tags[i]});
    stats.appended += end - at;
    at = end;
  }
  frontier_ = true;
  return stats;
}

void Session::Advance(std::int32_t token, const CancelCheck& cancelled) {
  if (!frontier_)
    throw std::logic_error("Muse-Glimmer decode without a prefilled prompt");
  if (history_.size() >= engine_.ContextLimit())
    throw ContextLimitError(
        "Muse-Glimmer context of " + std::to_string(engine_.ContextLimit()) +
        " tokens is full (raise --muse-ctx, at most 32768)");
  if (cancelled && cancelled())
    throw CancelledError();
  const std::int32_t ids[1] = {token};
  frontier_ = false;
  try {
    AppendOptions options;
    TapOutput taps;
    if (observer_)
      options.taps = {observer_->WantedLayers(), TapRows::kAll};
    engine_.Append(ids, options, observer_ ? &taps : nullptr);
    if (observer_)
      observer_->OnRows(history_.size(), taps);
  } catch (...) {
    Reset();
    throw;
  }
  history_.push_back({token, 0});
  frontier_ = true;
}

std::vector<float> Session::AppendBlock(std::span<const std::int32_t> ids,
                                        const CancelCheck& cancelled,
                                        std::span<std::int32_t> predictions,
                                        std::size_t valid_vocab) {
  if (history_.empty())
    throw std::logic_error("Muse-Glimmer block append without a prompt");
  if (ids.empty())
    throw std::invalid_argument("Muse-Glimmer block append of no tokens");
  if (history_.size() + ids.size() > engine_.ContextLimit())
    throw ContextLimitError(
        "Muse-Glimmer context of " + std::to_string(engine_.ContextLimit()) +
        " tokens is full (raise --muse-ctx, at most 32768)");
  if (cancelled && cancelled())
    throw CancelledError();
  frontier_ = false;
  std::vector<float> logits;
  try {
    AppendOptions options;
    TapOutput taps;
    if (observer_) {
      options.taps = {observer_->WantedLayers(), TapRows::kAll};
      taps.device = observer_->BorrowTaps(engine_, ids.size());
    }
    engine_.Append(ids, options, observer_ ? &taps : nullptr);
    if (predictions.size() != ids.size() ||
        !engine_.TryArgmaxRows(predictions, valid_vocab))
      logits = engine_.AllLogits();
    if (observer_)
      observer_->OnRows(history_.size(), taps);
  } catch (...) {
    Reset();
    throw;
  }
  for (const auto id : ids)
    history_.push_back({id, 0});
  frontier_ = true;
  return logits;
}

void Session::TruncateTo(std::size_t n) {
  if (n > history_.size())
    throw std::invalid_argument("Muse-Glimmer truncation beyond the history");
  if (n == history_.size())
    return;
  engine_.Truncate(n);
  history_.resize(n);
  frontier_ = false;
  if (observer_)
    observer_->OnTruncate(n);
}

std::vector<float> Session::Logits() {
  if (!frontier_)
    throw std::logic_error("Muse-Glimmer logits without a frontier");
  return engine_.LastLogits();
}

}  // namespace muse_glimmer
