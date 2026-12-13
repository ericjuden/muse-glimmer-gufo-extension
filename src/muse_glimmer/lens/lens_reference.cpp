// SPDX-License-Identifier: MIT
// TEST-ONLY (see lens_reference.hpp).
#include "muse_glimmer/lens/lens_reference.hpp"

#include <stdexcept>

#include "muse_glimmer/lens/half.hpp"

namespace muse_glimmer::lens {

void ReferenceJApplier::Apply(std::uint32_t layer, std::span<const float> rows,
                              std::size_t count, std::vector<float>* out) {
  const std::size_t d = lens_.d_model();
  if (rows.size() != count * d)
    throw std::invalid_argument("rows have the wrong size");
  const auto j = lens_.J(layer);
  out->assign(count * d, 0.0F);
  for (std::size_t r = 0; r < count; ++r) {
    for (std::size_t i = 0; i < d; ++i) {
      double acc = 0.0;
      for (std::size_t k = 0; k < d; ++k)
        acc += static_cast<double>(HalfToFloat(j[i * d + k])) *
               static_cast<double>(rows[r * d + k]);
      (*out)[r * d + i] = static_cast<float>(acc);
    }
  }
}

}  // namespace muse_glimmer::lens
