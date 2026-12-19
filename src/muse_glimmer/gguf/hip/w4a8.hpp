// SPDX-License-Identifier: MIT
// Opt-in dynamic INT8 activations on Meta's 1.5 target Q4_K layout.
#pragma once

#include <array>
#include <span>

#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/hip/gguf_device_model.hpp"

namespace muse_glimmer::w4a8 {

// Shared by W4A8 and exact FP32. The target checks the official model
// configuration first. The DFlash-2 drafter scans its own matrices
// separately and falls back on any unsupported shape, type or group.
bool IsUniformCandidate(const GgufFiles& files);
bool HasUniformGroups(std::span<const GgufDeviceTensor> weights,
                      hipStream_t stream);

// Convert a verified layer matrix in place. The owner marks its
// descriptor kW4A8 after enqueueing this operation.
void RepackLayer(void* data, const GgufDeviceTensor& w, hipStream_t stream);

// One engine stream owns this workspace. Prepare once at each activation
// boundary, then reuse the packed rows until the next boundary.
class Workspace {
public:
  static constexpr std::size_t kMaxWidth = 19968;
  static constexpr std::size_t kBytes =
      gguf_plan::kChunkRows *
      (kMaxWidth + kMaxWidth / 32 * sizeof(float) + sizeof(float));
  void Allocate(hipStream_t stream);
  // Passing a norm weight fuses the hidden-state RMS norm into the pack.
  // For a gated projection, other is the 4096-wide attention gate or
  // the 19968-wide FFN up projection. The original FP32 inputs are retained.
  void Prepare(const float* in, std::size_t rows, std::size_t width,
               hipStream_t stream, const float* norm_weight = nullptr,
               float eps = 0.F, GgufLayout layout = GgufLayout::kCanonical,
               const float* other = nullptr);
  // Output capacity must cover gguf_plan::PaddedRows(rows) rows.
  void Project(const GgufDeviceTensor& w, float* out, hipStream_t stream) const;
  // Q, gate, K and V share one 6656-wide packed activation. Each output
  // requires its own PaddedRows(rows) by matrix.rows allocation.
  void ProjectAttention(const std::array<GgufDeviceTensor, 4>& weights,
                        const std::array<float*, 4>& outputs,
                        hipStream_t stream) const;

private:
  template<class Outputs>
  void ProjectTiles(Outputs outputs, int channels, hipStream_t stream) const;
  native::DeviceBuffer packed_, sums_, scales_;
  std::size_t rows_ = 0, width_ = 0;
  GgufLayout layout_ = GgufLayout::kCanonical;
};

}  // namespace muse_glimmer::w4a8
