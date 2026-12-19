// SPDX-License-Identifier: MIT
// Opt-in dynamic INT8 activations on Meta's 1.5 target Q4_K layout.
#pragma once

#include <span>

#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/hip/gguf_device_model.hpp"

namespace muse_glimmer::w4a8 {

// Shared by W4A8 and the exact FP32 target. The FP32 engine falls back
// to the generic kernels when either check returns false.
bool IsUniformCandidate(const GgufFiles& files);
bool HasUniformGroups(std::span<const GgufDeviceTensor> weights,
                      hipStream_t stream);

// One engine stream owns this workspace. Prepare once at each activation
// boundary, then reuse the packed rows until the next boundary.
class Workspace {
public:
  static constexpr std::size_t kMaxWidth = 19968;
  static constexpr std::size_t kBytes =
      gguf_plan::kChunkRows *
      (2 * kMaxWidth + kMaxWidth / 32 * (sizeof(int) + sizeof(float)) +
       sizeof(float));
  void Allocate(hipStream_t stream);
  void Prepare(const float* in, std::size_t rows, std::size_t width,
               hipStream_t stream);
  // Output capacity must cover gguf_plan::PaddedRows(rows) rows.
  void Project(const GgufDeviceTensor& w, float* out, hipStream_t stream) const;

private:
  native::DeviceBuffer packed_, sums_, scales_, panels_, panel_sums_;
  std::size_t rows_ = 0, width_ = 0;
};

}  // namespace muse_glimmer::w4a8
