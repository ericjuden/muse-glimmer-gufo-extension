// Session: one conversation's token history on one engine, with prefix reuse
// by truncation. Own work (MIT). The prefix-reuse and cancellation structure
// follows the frontier handling of mecattaf/hy-memory-gufo-extension 8f420cae
// (src/hymemory/runner.cpp, Apache-2.0, same author); the cache there is
// replaced by Engine::Truncate. HIP-free: the tests drive it with a fake or
// the CPU reference engine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

#include "engine.hpp"

namespace muse_glimmer {

// The prompt does not fit the engine's context, or the context filled up.
class ContextLimitError : public std::length_error {
public:
  using std::length_error::length_error;
};

// The cancellation check fired between engine calls.
class CancelledError : public std::runtime_error {
public:
  CancelledError() : std::runtime_error("generation cancelled") {}
};

// An embedding row replacing the input of one prompt position (image feature).
struct PromptRow {
  std::size_t index = 0;   // position in Prompt::ids
  std::vector<float> row;  // FP32, width hidden
};

struct Prompt {
  std::vector<std::int32_t> ids;
  std::vector<PromptRow> rows;  // ascending, unique index, each < ids.size()
};

using CancelCheck = std::function<bool()>;

// Watches the rows the session feeds the engine (release 0.3.0: the DFlash
// drafter needs the target's tap rows of every position it will see). Unset
// by default, so the released provider's calls are unchanged.
class RowObserver {
public:
  virtual ~RowObserver() = default;
  // The taps to request on every append; TapRows::kAll is forced.
  virtual std::uint64_t WantedLayers() const = 0;
  // A null destination requests ordinary host taps. The observer may
  // shorten a prefill chunk to fit its device scratch when lending it.
  virtual DeviceTapBuffer BorrowPrefillTaps(Engine&, std::size_t&) {
    return {};
  }
  virtual DeviceTapBuffer BorrowTaps(Engine&, std::size_t) { return {}; }
  // `rows` were appended at positions first_position... with the taps asked
  // for. Called only after the engine call succeeded.
  virtual void OnRows(std::size_t first_position, const TapOutput& taps) = 0;
  // Positions >= n are gone (truncation, reuse, reset).
  virtual void OnTruncate(std::size_t n) = 0;
  // Several sessions (sequences.hpp): the positions this observer could give
  // another session, and taking the first n of `from` (another session's
  // observer of the same kind). False, changing nothing, when it cannot.
  virtual std::size_t PrefixRows() const { return 0; }
  virtual bool CopyPrefix(RowObserver& /*from*/, std::size_t /*n*/) {
    return false;
  }
};

struct PrefillStats {
  std::size_t reused = 0;    // positions kept from the earlier history
  std::size_t appended = 0;  // positions the engine computed
};

class Session {
public:
  // Tokens per Engine::Append during prefill; cancellation is checked between
  // chunks. Every chunk is appended at the current length, so the arithmetic
  // does not depend on the chunking.
  static constexpr std::size_t kDefaultPrefillChunk = 1024;

  explicit Session(Engine& engine, std::vector<std::int32_t> stop_ids,
                   std::size_t prefill_chunk = kDefaultPrefillChunk);

  // Makes the engine hold exactly `prompt` with logits for its last position.
  // Keeps the longest prefix shared with the current history (equal ids and
  // equal embedding rows), but always recomputes at least the last token so
  // the logits exist. Throws ContextLimitError when the prompt does not fit,
  // std::invalid_argument for an empty prompt or malformed rows, and
  // CancelledError when `cancelled` fires (the history then holds the
  // positions computed so far, never more).
  PrefillStats Prefill(const Prompt& prompt, const CancelCheck& cancelled);

  // The positions Prefill would keep from the history for `prompt` (at most
  // its length - 1).
  std::size_t SharedPrefix(const Prompt& prompt) const;
  // Takes the first n positions of `from`, another session over a view of
  // the same engine: their cache rows (Engine::CopyPrefix, and the
  // observer's) and their history. Fewer when the observer holds fewer.
  // Returns the positions taken: 0, changing nothing, when fewer than
  // `minimum` can be copied.
  std::size_t AdoptPrefix(Session& from, std::size_t n,
                          std::size_t minimum = 1);

  // Appends one generated token. Throws ContextLimitError when the context is
  // full, CancelledError when cancelled.
  void Advance(std::int32_t token, const CancelCheck& cancelled);

  // Logits of the last position (FP32, full engine vocabulary).
  std::vector<float> Logits();

  // Speculative decoding (release 0.3.0). Appends `ids` after the history in
  // one engine call and returns the logits of every appended row (rows x the
  // engine's vocabulary, row-major). Needs a prefilled history; the frontier
  // flag after the call belongs to the last row. Throws ContextLimitError when
  // the block does not fit and CancelledError when cancelled; any other
  // engine failure resets the session. A greedy verifier may supply one
  // prediction slot per row. An empty return then means the engine filled
  // those slots directly. Otherwise use the returned logits as usual.
  std::vector<float> AppendBlock(std::span<const std::int32_t> ids,
                                 const CancelCheck& cancelled,
                                 std::span<std::int32_t> predictions = {},
                                 std::size_t valid_vocab = 0);
  // Keeps the first n history positions (n <= Length()). The frontier is lost:
  // the next AppendBlock or Prefill rebuilds it.
  void TruncateTo(std::size_t n);
  void SetObserver(RowObserver* observer) { observer_ = observer; }

  bool IsStop(std::int32_t id) const;
  bool HasFrontier() const { return frontier_; }
  std::size_t Length() const { return history_.size(); }
  std::size_t ContextLimit() const { return engine_.ContextLimit(); }
  void Reset();
  Engine& engine() { return engine_; }

private:
  struct Entry {
    std::int32_t id = 0;
    std::uint64_t tag = 0;  // 0 for a plain token, else hash of its row
  };
  Engine& engine_;
  std::vector<std::int32_t> stop_ids_;
  std::size_t chunk_;
  std::vector<Entry> history_;
  bool frontier_ = false;  // engine logits belong to history_.back()
  RowObserver* observer_ = nullptr;
};

}  // namespace muse_glimmer
