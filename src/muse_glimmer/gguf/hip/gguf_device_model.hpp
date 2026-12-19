// The GGUF weights on the device. Own work (MIT). Every tensor is uploaded
// as stored in the file (K-quant blocks unchanged, F32 norm weights), one
// device allocation per tensor, through the SDK's WeightUpload (the same use
// as hip/device_model.hip: the file is opened read-only and never mapped).
// Verified uniform layer matrices can then be tiled in place.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/hip/native_ops.hpp"

namespace muse_glimmer {

enum class GgufLayout { kCanonical, kW4A8, kCompact };

struct GgufDeviceTensor {
  const void* data = nullptr;
  QuantType type = QuantType::kF32;
  std::size_t cols = 0;       // row width (the input side of a matrix)
  std::size_t rows = 0;       // row count (its output side)
  std::size_t row_bytes = 0;  // bytes of one stored row
  GgufLayout layout = GgufLayout::kCanonical;
  const float* f32() const { return static_cast<const float*>(data); }
};

class GgufDeviceModel {
public:
  using Log = std::function<void(std::string_view)>;

  // Allocates every tensor first (an out-of-memory stops before any read),
  // then uploads them. The device memory claim is printed by the caller
  // before this runs.
  GgufDeviceModel(const GgufFiles& files, const Log& log);
  GgufDeviceModel(const GgufDeviceModel&) = delete;
  GgufDeviceModel& operator=(const GgufDeviceModel&) = delete;

  const GgufDeviceTensor& Get(GgufRole role, int layer = -1) const;
  // Only after the full uniform-group scan. Leaves embeddings, the shared
  // output head and all norm weights in their canonical layout.
  void RepackLayers(GgufLayout layout, hipStream_t stream);
  std::uint64_t ResidentBytes() const noexcept { return resident_; }
  double upload_seconds() const noexcept { return upload_seconds_; }

private:
  std::size_t Index(GgufRole role, int layer) const;

  std::size_t layers_ = 0;
  std::vector<native::DeviceBuffer> buffers_;
  std::vector<GgufDeviceTensor> tensors_;
  std::uint64_t resident_ = 0;
  double upload_seconds_ = 0.0;
};

}  // namespace muse_glimmer
