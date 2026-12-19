// The speculative decoding step of the GGUF provider. Own work (MIT).
//
// Package Q4's `draft/speculation.*` (the same loop, written for scripted
// engines) is not part of this branch; this is the runner's own thin round
// over Session (docs/RUNNER.md, "Speculative step"). HIP-free: the tests drive
// it with a scripted engine and a scripted drafter.
//
// Protocol (sample-then-match). The step keeps one token "pending": selected
// and published to the host, its row not yet in the engine. A step
//   1. selects the pending token from the frontier logits if there is none;
//   2. asks the drafter for up to n tokens after it and appends
//      [pending, d1..dn] in one engine call (n = 0 without a drafter);
//   3. samples every row's logits in order with the host sampler: row i's
//      sample is published; it is accepted draft i+1 while it equals it;
//   4. at the first mismatch (or after the last row) the sample becomes the
//      new pending token and the engine is truncated to the rows through the
//      last accepted draft.
// Every published token is exactly one sampler draw on exactly the logits an
// undrafted loop would have used, so with equal logits the output (and the
// sampler's random stream) equals the undrafted loop's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "muse_glimmer/generation.hpp"
#include "muse_glimmer/gguf/round_profile.hpp"
#include "muse_glimmer/session.hpp"

namespace muse_glimmer::gguf {

// What the runner needs of a drafter (Q4's `Drafter`, adapted in
// runner_seams.cpp; scripted in the tests).
class DraftSource : public RowObserver {
public:
  // True if the drafter will bound verification using its own scores.
  virtual bool SetConfidenceVerification(bool) { return false; }
  // Most proposals one Propose call may return.
  virtual std::uint32_t MaxProposals() const = 0;
  // Up to n tokens that may follow `anchor`, which sits at `position`. The
  // context rows of all positions below `position` have been delivered through
  // OnRows. May return fewer than n (including none).
  virtual std::vector<std::int32_t> Propose(std::int32_t anchor,
                                            std::size_t position,
                                            std::size_t n) = 0;
};

struct StepConfig {
  std::size_t draft_max = 0;    // 0: no proposals
  std::size_t valid_vocab = 0;  // ids the sampler may pick (the tokenizer's)
  bool stop_at_eos = true;
};

struct StepOutput {
  std::vector<Selection> selections;  // published, in order, no stop among them
  bool stop = false;                  // a stop id was sampled (not published)
  std::optional<gufo::sampling::TokenLogprobs> terminal_logprobs;
  std::size_t draft_rounds = 0;
  std::size_t draft_tokens = 0;
  std::size_t draft_accepted_tokens = 0;
};

class SpecDecoder {
public:
  // `drafter` may be null (then every step proposes nothing). The session,
  // the drafter and the sampler outlive the decoder.
  SpecDecoder(Session& session, DraftSource* drafter, StepConfig config);

  // Forgets the pending token (a new prompt, a failure, an invalidated slot).
  void Reset() {
    pending_.reset();
    last_accepted_.reset();
  }
  bool HasPending() const { return pending_.has_value(); }
  // The host can reuse this decoder across requests with different EOS rules.
  void SetStopAtEos(bool stop) { config_.stop_at_eos = stop; }
  // Engine rows plus the pending token: what the host has seen published.
  std::size_t PublishedLength() const;

  // One decode step publishing between 1 and `max_tokens` tokens (or a stop).
  // The sampler is the host's: it is not modified except for its random stream
  // (CopyDrawStateFrom), as the host accepts the published tokens itself.
  StepOutput Step(std::size_t max_tokens, gufo::sampling::SamplerState& sampler,
                  const CancelCheck& cancelled);

  // Appends the pending token (one row) and drops it, restoring the frontier:
  // for callers that continue with the plain select/advance path.
  void Consume(const CancelCheck& cancelled);

  // ---- M4 (verify) ----
  // A drafter can choose how much of its block to verify. Otherwise use
  // AdaptiveDraftLimit on the last round's accepted count.
  void SetAdaptive(bool on) {
    const bool by_score = drafter_ && drafter_->SetConfidenceVerification(on);
    adaptive_ = on && !by_score;
  }
  // Opens and closes a RoundProfile round around every drafted round (tests
  // and benches; the provider never sets one). Null: nothing is timed.
  void SetProfile(RoundProfile* profile) { profile_ = profile; }
  // ---- end M4 (verify) ----

private:
  Session& session_;
  DraftSource* drafter_;
  StepConfig config_;
  std::optional<std::int32_t> pending_;
  bool adaptive_ = false;
  std::optional<std::size_t> last_accepted_;
  RoundProfile* profile_ = nullptr;
};

}  // namespace muse_glimmer::gguf
