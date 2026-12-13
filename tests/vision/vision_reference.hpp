// Test-only FP32 CPU reference of the Muse-Glimmer vision tower, adapter,
// projection and feature norm. Own work (MIT). Never linked into a shipped
// target (extension.cmake lists it in test targets only).
// Specification: transformers 5.17.0 modeling_muse_glimmer.py
// (MuseGlimmerVisionModel, MuseGlimmerVisionAdapter, get_image_features);
// no code copied.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "muse_glimmer/vision/geometry.hpp"
#include "muse_glimmer/vision/image_prompt.hpp"
#include "muse_glimmer/vision/plan.hpp"
#include "muse_glimmer/vision/weights.hpp"

namespace muse_glimmer::vision::test {

struct ReferenceLayer {
  std::vector<float> norm1_w, norm1_b, norm2_w, norm2_b;
  std::vector<float> q_w, q_b, k_w, k_b, v_w, v_b, proj_w, proj_b;
  std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
};

struct ReferenceWeights {
  std::vector<float> patch_embed, position_table;
  std::vector<float> ln_pre_w, ln_pre_b, ln_post_w, ln_post_b;
  std::vector<ReferenceLayer> layers;
  std::vector<float> adapter_fc1, adapter_fc2, projection;
};

ReferenceWeights LoadReferenceWeights(const TensorRecords& records,
                                      const VisionGeometry& geometry);

// Every stage, row-major. Token-level stages are in raster patch order.
struct ReferenceTrace {
  std::vector<float> embeddings;               // [tokens][hidden] patch + position
  std::vector<float> ln_pre;                   // [tokens][hidden]
  std::vector<std::vector<float>> layers;      // [layers][tokens][hidden]
  std::vector<float> tower;                    // [merged][out_hidden] after ln_post + merge
  std::vector<float> adapter;                  // [merged][projector]
  std::vector<float> projection;               // [merged][text_hidden]
  std::vector<float> features;                 // [merged][text_hidden] after the RMS norm
};

ReferenceTrace RunReference(const ReferenceWeights& weights,
                            const VisionGeometry& geometry,
                            std::span<const float> pixel_values,
                            std::size_t grid_h, std::size_t grid_w,
                            const PlanOptions& options = {});

// ImageEncoder over the reference, for CPU tests of the session hook.
class ReferenceImageEncoder final : public ImageEncoder {
public:
  ReferenceImageEncoder(ReferenceWeights weights, VisionGeometry geometry)
      : weights_(std::move(weights)), geometry_(std::move(geometry)) {}
  ImageFeatures Encode(const PreparedImage& image) override;
  std::size_t ResidentBytes() const override { return 0; }

private:
  ReferenceWeights weights_;
  VisionGeometry geometry_;
};

}  // namespace muse_glimmer::vision::test
