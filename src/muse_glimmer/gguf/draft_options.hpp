// Draft settings of the GGUF provider: what the host asked for, what
// --muse-draft-max says, and what is installed. Own work (MIT). HIP-free.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/text.hpp>
#include <optional>
#include <stdexcept>
#include <string>

namespace muse_glimmer::gguf {

// A DFlash block is 16 rows: the anchor and at most 15 proposals.
inline constexpr std::uint32_t kMaxDraftTokens = 15;
// The article's prose setting; README says 15 for tool-calling turns.
inline constexpr std::uint32_t kDefaultDraftTokens = 4;
// Host-side defaults of the provider (TextSpeculativeDefaults).
inline constexpr std::uint32_t kHostDefaultDraftTokens = 4;
inline constexpr std::uint32_t kHostMinDraftTokens = 1;

// ---- M4 (verify): --muse-draft-adaptive ----
// After a round that accepted `accepted` of its proposals, the next round
// drafts at most min(maximum, 2 x accepted + 3): a missed round costs a short
// block, a fully accepted one grows back to the maximum within two rounds.
// The published tokens do not depend on it (the verify pass decides every
// token), only the rows a round computes.
inline constexpr std::size_t AdaptiveDraftLimit(std::size_t maximum,
                                                std::size_t accepted) {
  return std::min(maximum, 2 * accepted + 3);
}
// ---- end M4 (verify) ----

struct DraftSettings {
  // 0 means drafting is off and the drafter is never loaded.
  std::uint32_t max_tokens = 0;
  // Where the drafter file comes from is the caller's: this says only whether
  // the request needs one.
  bool drafter_required = false;
};

// Validate the request before discovering companions. A zero limit skips both
// the explicit drafter path and the search for one beside the model.
//
// Rules (docs/RUNNER.md):
//  - the host's mtp and dspark backends are refused: this model has only
//    DFlash;
//  - explicit --speculative off disables even a bundled drafter;
//  - otherwise --muse-draft-max N, 0..15, wins; 0 turns drafting off;
//  - else with the host's dflash2 backend, its max_draft_tokens clamped to 15
//    (the provider's declared default is 4);
//  - else 4 when a drafter is present, and 0 when none is;
//  - a requested drafting (backend dflash2, --muse-dflash, or a draft maximum
//    above 0 given explicitly) without a drafter is an error.
inline std::uint32_t RequestedDraftTokens(
    const gufo::ext::TextSpeculativeConfig& host,
    std::optional<std::int64_t> muse_draft_max) {
  using Backend = gufo::ext::TextSpeculativeBackend;
  if (host.backend == Backend::kMtp || host.backend == Backend::kDSpark)
    throw std::invalid_argument(
        "Muse-Glimmer has only a DFlash drafter (use --speculative dflash2 or "
        "--muse-dflash)");
  if (host.backend == Backend::kDFlash && host.min_draft_tokens != 1)
    throw std::invalid_argument(
        "DFlash requires --min-draft-tokens 1; bound blocks with "
        "--muse-draft-max");
  if (muse_draft_max &&
      (*muse_draft_max < 0 ||
       *muse_draft_max > static_cast<std::int64_t>(kMaxDraftTokens)))
    throw std::invalid_argument("--muse-draft-max must be between 0 and " +
                                std::to_string(kMaxDraftTokens) + ", not " +
                                std::to_string(*muse_draft_max));
  // kDisabled alone also means the host left drafting up to the provider.
  if (host.off)
    return 0;
  if (muse_draft_max)
    return static_cast<std::uint32_t>(*muse_draft_max);
  if (host.backend == Backend::kDFlash)
    return std::min<std::uint32_t>(host.max_draft_tokens, kMaxDraftTokens);
  return kDefaultDraftTokens;
}

inline DraftSettings ResolveDraft(const gufo::ext::TextSpeculativeConfig& host,
                                  std::optional<std::int64_t> muse_draft_max,
                                  bool explicit_drafter, bool drafter_found) {
  const auto wanted = RequestedDraftTokens(host, muse_draft_max);
  DraftSettings settings;
  if (wanted == 0)
    return settings;  // off: nothing is required, nothing is loaded
  settings.drafter_required =
      host.backend == gufo::ext::TextSpeculativeBackend::kDFlash ||
      explicit_drafter || muse_draft_max.has_value();
  if (!drafter_found) {
    if (settings.drafter_required)
      throw std::invalid_argument(
          "drafting needs the DFlash drafter: pass --muse-dflash <file> or "
          "put dflash-kquant.gguf beside the model (--muse-draft-max 0 turns "
          "drafting off)");
    return settings;  // nothing to draft with: plain decoding
  }
  settings.max_tokens = wanted;
  return settings;
}

}  // namespace muse_glimmer::gguf
