// The Muse-Glimmer text weights on the device: every tensor of an
// UploadPlan, BF16 unchanged. Own work (MIT); the per-layer weight owner and
// the drain-before-unwind rule follow mecattaf/hy-memory-gufo-extension
// 8f420cae src/hymemory/text_internal.hpp (LayerWeights, Load,
// DrainUploads; same author).
//
// Loading reads the shards with Gufo's bounded WeightUpload pipeline
// (gufo::hip::WeightUpload, an experimental header listed in docs/HEADERS.md):
// 16 MiB reads at file offsets into pinned host staging buffers, then an
// asynchronous copy to the device. No shard is ever mapped, so the DMA never
// reads a file mapping (the cold-NFS stall recorded in
// unlimited-svg-gufo-extension 8770ca92 docs/QUALITY.md section 6) and
// nothing larger than the staging buffers is resident on the host.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

#include "muse_glimmer/hip/native_ops.hpp"
#include "muse_glimmer/hip/upload_plan.hpp"

namespace muse_glimmer {

struct DeviceLayer {
  native::DeviceBuffer input_norm, q, k, v, gate, o, post_attention_norm,
      pre_feedforward_norm, mlp_gate, mlp_up, mlp_down, post_feedforward_norm;
  std::uint64_t Bytes() const noexcept;
};

class DeviceModel {
public:
  using Log = std::function<void(std::string_view)>;
  // Allocates every tensor first (an allocation failure stops before any
  // read), then uploads. Throws std::runtime_error naming the failing step.
  DeviceModel(const UploadPlan& plan, const Log& log);
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  const TextConfig& text() const noexcept { return text_; }
  const void* embedding() const noexcept { return embedding_.data(); }
  const void* final_norm() const noexcept { return final_norm_.data(); }
  const void* head() const noexcept {
    return head_tied_ ? embedding_.data() : head_.data();
  }
  const DeviceLayer& layer(std::size_t i) const { return layers_.at(i); }
  std::uint64_t ResidentBytes() const noexcept;
  double upload_seconds() const noexcept { return upload_seconds_; }

private:
  native::DeviceBuffer& Destination(const UploadItem& item);

  TextConfig text_;
  native::DeviceBuffer embedding_, final_norm_, head_;
  std::vector<DeviceLayer> layers_;
  bool head_tied_ = false;
  double upload_seconds_ = 0.0;
};

}  // namespace muse_glimmer
