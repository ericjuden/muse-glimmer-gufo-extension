// SPDX-License-Identifier: MIT
// TEST-ONLY. The scalar CPU J applier: y = J h with double accumulation. It is
// the oracle of muse_glimmer.lens_reference_tiny and is never a source of a
// provider target (no CPU is ever shipped).
#pragma once

#include <utility>

#include "muse_glimmer/lens/lens_file.hpp"
#include "muse_glimmer/lens/lens_service.hpp"

namespace muse_glimmer::lens {

class ReferenceJApplier final : public JApplier {
public:
  explicit ReferenceJApplier(LensFile lens) : lens_(std::move(lens)) {}
  void Apply(std::uint32_t layer, std::span<const float> rows, std::size_t count,
             std::vector<float>* out) override;

private:
  LensFile lens_;
};

}  // namespace muse_glimmer::lens
