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

  // Appends one generated token. Throws ContextLimitError when the context is
  // full, CancelledError when cancelled.
  void Advance(std::int32_t token, const CancelCheck& cancelled);

  // Logits of the last position (FP32, full engine vocabulary).
  std::vector<float> Logits();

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
};

}  // namespace muse_glimmer
