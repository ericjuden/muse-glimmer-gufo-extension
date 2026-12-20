// DFlash drafter interface of the quantized Muse-Glimmer release. Own work
// (MIT). HIP-free: the device drafter (package Q7), the test-only CPU
// reference (dflash_reference.hpp) and the speculation loop (speculation.hpp)
// all code against this header.
//
// The drafter follows llama.cpp b11719's plain DFlash graph
// (docs/MODEL-CONTRACTS.md, "DFlash drafter graph"): features of the target's
// layer inputs are fused by fc and enc.output_norm into per-layer K/V of the
// drafter, and one forward pass over [anchor, mask, ..., mask] predicts every
// block position at once.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "../engine.hpp"
#include "../gguf/draft_host.hpp"

// DraftHost (gguf/draft_host.hpp) is the one declaration of the seam between
// the target engine and the drafter. The drafter has no embedding table and no
// head of its own: it borrows the target's (llama.cpp src/models/dflash.cpp:947
// and :1063). The device drafter reads the target's raw token_embd rows through
// GgufEngine::RawEmbedRows; see docs/MODEL-CONTRACTS.md, "Block input".

namespace muse_glimmer {

// One sequence's drafter state: the injected context features (per-layer K/V
// of every position the target has computed) and nothing else; a Propose does
// not change the state.
class Drafter {
public:
  virtual ~Drafter() = default;

  // Context rows: tap_rows holds n rows of [tap layers][hidden] floats, that is
  // [n][5][6656] for the real drafter, the target's layer-input features of
  // positions first_position .. first_position + n - 1 in the order of
  // dflash.target_layers (the engine's taps of layers 1, 13, 25, 37, 49).
  // first_position must equal the current context length. Throws
  // std::invalid_argument for a wrong size or position and std::length_error
  // when the context limit is exceeded.
  virtual void AppendContext(std::span<const float> tap_rows,
                             std::uint32_t first_position) = 0;

  // Optional tap shortcut. The engine can write into idle context
  // scratch after Propose. AppendDeviceContext consumes a prefix of those
  // rows before the next AppendContext or Propose can reuse the scratch.
  virtual DeviceTapBuffer BorrowTaps(Engine&, std::size_t) { return {}; }
  virtual void AppendDeviceContext(std::size_t, std::uint32_t) {
    throw std::logic_error("DFlash drafter has no device tap buffer");
  }

  // Drops the context of positions >= n (n <= context length).
  virtual void Truncate(std::uint32_t n) = 0;

  // When enabled the drafter chooses a prefix after scoring all n tokens.
  // A false return leaves width control with the caller.
  virtual bool SetConfidenceVerification(bool, DraftHost&) { return false; }

  // Proposes n tokens (1 <= n <= BlockSize() - 1) for positions position + 1 ..
  // position + n, given the anchor token at `position`. The context must hold
  // exactly the positions 0 .. position - 1. The block is [anchor, mask * n]:
  // its length is n + 1, so n changes the attention inside the block and a
  // proposal of n is not a prefix of a proposal of n + 1. Confidence
  // verification can return fewer than n from that same block.
  virtual std::vector<TokenId> Propose(TokenId anchor, std::uint32_t position,
                                       std::uint32_t n, DraftHost& host) = 0;

  // The trained block size (dflash.block_size, 16).
  virtual std::size_t BlockSize() const = 0;

  // Context positions held (0 when the drafter does not say).
  virtual std::size_t ContextLength() const { return 0; }
  // As Engine::CopyPrefix: the first n context positions of `from`, a view
  // of another sequence of the same drafter. False, changing nothing, when
  // the drafters cannot share rows.
  virtual bool CopyContext(Drafter& /*from*/, std::uint32_t /*n*/) {
    return false;
  }
};

class DflashFiles;

// The device drafter (package Q7, src/muse_glimmer/draft/hip/). Returns null
// and sets *error when it cannot be built. Declared here so that the runner
// and the speculation loop compile without HIP.
std::unique_ptr<Drafter> CreateHipDrafter(const DflashFiles& files,
                                          std::uint32_t context,
                                          std::string* error,
                                          std::size_t sequences = 1);

}  // namespace muse_glimmer
