// The speculative generation loop: one Engine, one Drafter, the host sampler.
// Own work (MIT). The accept rule is llama.cpp b11719's
// common_sampler_sample_and_accept_n (common/sampling.cpp:690-722): the token
// the sampler picks from the verification row before a draft token must equal
// that draft token for it to be accepted, so the output ids are the ids of the
// undrafted loop (generation.hpp, Generate) for the same sampler stream.
// HIP-free; the tests drive it with scripted engines.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "../engine.hpp"
#include "../generation.hpp"
#include "../gguf/round_profile.hpp"
#include "../session.hpp"
#include "drafter.hpp"

namespace muse_glimmer {

struct SpeculationCounters {
  std::uint64_t rounds = 0;    // verification passes with at least one draft
  std::uint64_t drafted = 0;   // draft tokens sent to verification
  std::uint64_t accepted = 0;  // of those, tokens the sampler agreed with
  std::uint64_t steps = 0;     // single-token steps (no draft that step)
};

struct SpeculationOptions {
  // --muse-draft-max: at most this many drafts per round. 0 turns drafting off.
  std::size_t draft_max = 0;
  // Rows per Engine::Append while prefilling (the arithmetic does not depend
  // on it); cancellation is checked between chunks.
  std::size_t prefill_chunk = Session::kDefaultPrefillChunk;
  // ---- M4 (verify) ----
  // After a round that accepted a drafts, the next drafts at most
  // min(draft_max, 2a + 3) (gguf/draft_options.hpp AdaptiveDraftLimit).
  bool adaptive = false;
  // Opened and closed around every drafted round when set (benches).
  RoundProfile* profile = nullptr;
  // ---- end M4 (verify) ----
};

class Speculator {
public:
  // `drafter` and `host` may be null: drafting is then off. `tap_layers` are
  // the engine tap layers whose rows the drafter wants, in the order of
  // dflash.target_layers (DflashConfig::TapLayers(), 1, 13, 25, 37, 49).
  // `stop_ids` are the ids that end generation (Session's stop ids).
  Speculator(Engine& engine, Drafter* drafter, DraftHost* host,
             std::vector<std::uint32_t> tap_layers,
             std::vector<std::int32_t> stop_ids, SpeculationOptions options);

  bool DraftingEnabled() const;

  // Makes the engine (and the drafter's context) hold exactly `prompt`, with
  // logits for its last position. No prefix is reused: both are reset first.
  // Throws ContextLimitError, std::invalid_argument for an empty or malformed
  // prompt, CancelledError when `cancelled` fires.
  void Prefill(const Prompt& prompt, const CancelCheck& cancelled);

  // The undrafted loop of generation.hpp with rounds of drafting inside: the
  // same tokens, finish reason and callback sequence as Generate(Session&, ...)
  // on the same prefilled engine and sampler.
  GenerationResult Generate(gufo::sampling::SamplerState& sampler,
                            const GenerationOptions& options,
                            const CancelCheck& cancelled,
                            const std::function<bool(std::int32_t)>& on_token);

  const SpeculationCounters& counters() const { return counters_; }

private:
  void AppendRows(std::span<const std::int32_t> ids,
                  std::span<const EmbeddingOverride> overrides,
                  TapOutput* taps);
  void FeedDrafter(const TapOutput& taps, std::size_t first_row,
                   std::size_t rows, std::size_t first_position);
  bool IsStop(std::int32_t id) const;

  Engine& engine_;
  Drafter* drafter_;
  DraftHost* host_;
  std::vector<std::uint32_t> tap_layers_;
  std::vector<std::int32_t> stop_ids_;
  SpeculationOptions options_;
  SpeculationCounters counters_;
};

}  // namespace muse_glimmer
