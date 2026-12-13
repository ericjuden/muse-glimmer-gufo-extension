// SPDX-License-Identifier: MIT
// The seam between the GGUF target engine and the DFlash drafter (plan
// muse-q4, "Seams"). HIP-free. The target engine (GgufEngine) and the
// test-only FP32 reference (ReferenceEngine) implement it; the drafter and the
// speculation loop use it. Own work.
//
// If gguf/gguf_engine.hpp (package q4/engine) also needs DraftHost it must
// include this header and not declare the class a second time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace muse_glimmer {

using TokenId = std::int32_t;

class DraftHost {
public:
  virtual ~DraftHost() = default;

  // The FP32 input rows of `ids`, exactly what the target feeds layer 0 for
  // those tokens (embedding row, then the weightless RMS norm): n x hidden,
  // row-major. Throws std::invalid_argument for an id outside the vocabulary.
  virtual std::vector<float> EmbedRows(std::span<const TokenId> ids) = 0;

  // The target's output.weight applied to `n_rows` rows that are already
  // final-normed (the drafter's own output_norm output), without the target's
  // final norm; returns, per row, the id of the largest head output (lowest
  // id on ties). The logit scale and the soft cap are monotonic and are not
  // applied. `normed_rows` holds n_rows x hidden floats.
  virtual std::vector<TokenId> HeadArgmax(std::span<const float> normed_rows,
                                          std::size_t n_rows) = 0;
};

}  // namespace muse_glimmer
