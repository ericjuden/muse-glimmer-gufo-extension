// DFlash drafter interface of the quantized Muse-Glimmer release. Own work
// (MIT). HIP-free: the device drafter (package Q7), the test-only CPU
// reference (dflash_reference.hpp) and the speculation loop (speculation.hpp)
// all code against this header.
//
// The drafter follows llama.cpp b11719's plain DFlash graph (docs/MODEL-CONTRACTS.md,
// "DFlash drafter graph"): features of the target's layer inputs are fused by
// fc and enc.output_norm into per-layer K/V of the drafter, and one forward pass
// over [anchor, mask, ..., mask] predicts every block position at once.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "../engine.hpp"

#if __has_include("../gguf/gguf_engine.hpp")
// The engine package (Q2) declares DraftHost next to the engine that
// implements it.
#include "../gguf/gguf_engine.hpp"
#define MUSE_GLIMMER_DRAFT_HOST_FROM_ENGINE 1
#endif

namespace muse_glimmer {

using TokenId = std::int32_t;

#ifndef MUSE_GLIMMER_DRAFT_HOST_FROM_ENGINE
// Stand-in with the signatures fixed in the plan ("Seams"), used until the
// engine package lands; the integration drops it.
//
// The drafter has no embedding table and no head of its own: it borrows the
// target's (llama.cpp src/models/dflash.cpp:947 and :1063).
class DraftHost {
public:
  virtual ~DraftHost() = default;

  // The target's token_embd rows for `ids` as FP32, row-major
  // [ids.size()][hidden], as the DFlash graph reads them (ggml_get_rows of
  // token_embd, no scale and no norm: docs/MODEL-CONTRACTS.md, "Block input").
  virtual std::vector<float> EmbedRows(std::span<const TokenId> ids) = 0;

  // The target's output.weight applied to `normed_rows` ([n_rows][hidden],
  // already through the drafter's output_norm), argmax per row (lowest id on
  // ties). The target's logit scale and soft cap are monotonic and skipped.
  virtual std::vector<TokenId> HeadArgmax(std::span<const float> normed_rows,
                                          std::size_t n_rows) = 0;
};
#endif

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

  // Drops the context of positions >= n (n <= context length).
  virtual void Truncate(std::uint32_t n) = 0;

  // Proposes n tokens (1 <= n <= BlockSize() - 1) for positions position + 1 ..
  // position + n, given the anchor token at `position`. The context must hold
  // exactly the positions 0 .. position - 1. The block is [anchor, mask * n]:
  // its length is n + 1, so n changes the attention inside the block and a
  // proposal of n is not a prefix of a proposal of n + 1.
  virtual std::vector<TokenId> Propose(TokenId anchor, std::uint32_t position,
                                       std::uint32_t n, DraftHost& host) = 0;

  // The trained block size (dflash.block_size, 16).
  virtual std::size_t BlockSize() const = 0;
};

class DflashFiles;

// The device drafter (package Q7, src/muse_glimmer/draft/hip/). Returns null
// and sets *error when it cannot be built. Declared here so that the runner
// and the speculation loop compile without HIP.
std::unique_ptr<Drafter> CreateHipDrafter(const DflashFiles& files,
                                          std::uint32_t context,
                                          std::string* error);

}  // namespace muse_glimmer
