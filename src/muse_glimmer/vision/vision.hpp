// Muse-Glimmer vision tower, adapter and projection on the device (HIP,
// gfx1151, BF16 weights as published). HIP-free interface; implementation in
// vision.hip. Own work (MIT); the structure (weights uploaded once, scratch
// reused per image, one stream, cancellation between blocks) follows
// mecattaf/unlimited-svg-gufo-extension 8770ca92 src/unlimited_svg/vision.hip
// (MIT).
//
// Precision: the transformers BF16 graph's rounding points (pixel rows cast
// to BF16, BF16 after every Linear, LayerNorm, RoPE, residual add, GELU and
// softmax; FP32 inside norms, softmax and GEMM accumulation; RoPE cos/sin
// rounded to BF16 as the reference casts them to the activation dtype). The
// result rows are BF16 values returned as FP32 for Engine overrides.
//
// Status: written and compiled; NOT executed in the code round. The first
// device run is muse_glimmer.gpu.vision (docs/RECIPES.md, "Vision tests").
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "geometry.hpp"
#include "image_prompt.hpp"
#include "weights.hpp"

namespace muse_glimmer::vision {

class DeviceVisionEncoder final : public ImageEncoder {
public:
  // Uploads every vision tensor (BF16, checked against the geometry) by
  // bounded pread chunks, then allocates nothing until the first Encode.
  // `cancelled` is polled between layers; when it returns true Encode throws
  // std::runtime_error("cancelled").
  DeviceVisionEncoder(const TensorRecords& records, VisionGeometry geometry,
                      std::function<bool()> cancelled = {});
  // The same tower fed from any weight source (the official safetensors or the
  // mmproj GGUF dequantized to BF16 on the fly). The source is only used
  // inside the constructor.
  DeviceVisionEncoder(const VisionWeightSource& source, VisionGeometry geometry,
                      std::function<bool()> cancelled = {});
  ~DeviceVisionEncoder() override;
  DeviceVisionEncoder(const DeviceVisionEncoder&) = delete;
  DeviceVisionEncoder& operator=(const DeviceVisionEncoder&) = delete;

  ImageFeatures Encode(const PreparedImage& image) override;
  std::size_t ResidentBytes() const override;

  // Encode from raw pixel rows (tests feed the reference's pixel_values).
  // `tower`, when not null, receives the merged tower output
  // [tokens / merge^2][out_hidden] as FP32 (BF16 values) for diagnosis.
  ImageFeatures EncodePixels(const std::vector<float>& pixel_values,
                             std::size_t grid_h, std::size_t grid_w,
                             std::vector<float>* tower = nullptr);

  // Device bytes Encode needs for an image of `patches` patches, beyond the
  // weights (activations, attention scores in chunks, staging).
  std::size_t ScratchBytesFor(std::size_t patches) const;
  const VisionGeometry& geometry() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace muse_glimmer::vision
