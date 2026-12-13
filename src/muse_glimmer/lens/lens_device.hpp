// SPDX-License-Identifier: MIT
// The device side of the lens: J kept as binary16 on the GPU, one layer at a
// time widened into an FP32 scratch matrix, and y = J h computed as an FP32
// GEMM (hipBLAS). HIP-free header; the implementation is lens_device.hip and
// is part of the HIP provider target only. No CPU path exists here.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "muse_glimmer/lens/lens_file.hpp"
#include "muse_glimmer/lens/lens_service.hpp"

namespace muse_glimmer::lens {

class DeviceJApplier : public JApplier {
public:
  // Reserves device memory for every J of `lens` (as binary16) plus an FP32
  // scratch of d_model^2 floats (177 MB at 6656). With `eager` every layer is
  // copied now, in file order, in 16 MiB steps; otherwise a layer is copied the
  // first time it is used. Returns null and sets `error` when there is no
  // device or the memory does not fit; never throws.
  static std::unique_ptr<DeviceJApplier> Create(const LensFile& lens, bool eager,
                                                std::string* error);

  // Bytes held on the device: J (binary16), the FP32 scratch, row buffers.
  virtual std::size_t DeviceBytes() const = 0;
  virtual std::size_t ResidentLayers() const = 0;
  // Wall seconds spent copying J to the device so far.
  virtual double UploadSeconds() const = 0;
};

}  // namespace muse_glimmer::lens
