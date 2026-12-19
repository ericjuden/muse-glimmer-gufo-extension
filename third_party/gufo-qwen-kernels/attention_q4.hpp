// Muse-Glimmer extension (MIT). Shared by the two wave64 launchers.
// The four independent projections use the same normalized activations.
// Order is Q, attention gate, K, V. Storage stays separate.
#pragma once

#include <hip/hip_runtime.h>

namespace muse_glimmer::gufo_kernels {

struct AttentionQ4 {
  const void* weights[4];
  float* outputs[4];

  static constexpr unsigned kInput = 6656;
  static constexpr unsigned kQuery = 4096;
  static constexpr unsigned kKey = 256;
};

// Caller validates the 1.5 geometry and compact Q4_K layout.
void LaunchAttentionQ4Rows(AttentionQ4 a, const float* x, unsigned width,
                           hipStream_t stream);
void LaunchAttentionQ4Full(AttentionQ4 a, const float* x, bool four_groups,
                           hipStream_t stream);

}  // namespace muse_glimmer::gufo_kernels
