// Muse-Glimmer vision geometry. Own work (MIT). The shape of the vision tower,
// adapter and projection as plain numbers, so that the official checkpoint
// (GeometryFromConfig) and the tiny test fixture share one code path.
// Specification: transformers 5.17.0 models/muse_glimmer (no code copied).
#pragma once

#include <cstddef>
#include <vector>

#include "../config.hpp"

namespace muse_glimmer::vision {

struct VisionGeometry {
  std::size_t layers = 50;
  std::size_t hidden = 1536;
  std::size_t heads = 16;
  std::size_t mlp = 8960;
  std::size_t patch = 14;
  std::size_t temporal_patch = 2;
  std::size_t merge = 2;
  // Side of the learned position table (32 x 32). It is also the attention
  // window in patches: window_size = pos_side * patch pixels (448).
  std::size_t pos_side = 32;
  std::size_t out_hidden = 6144;  // hidden * merge * merge
  std::size_t projector = 4096;   // adapter width
  std::size_t text_hidden =
      6656;  // projection output, the text embedding width
  double layer_norm_eps = 1e-5;
  double rope_theta = 10000.0;
  // The weightless RMS norm applied to the projected features before they
  // replace the <|patch|> embeddings (transformers `perception_emb_norm`,
  // eps = text rms_norm_eps).
  double feature_norm_eps = 1e-5;
  // true: full attention over the whole image; false: 448-pixel windows.
  std::vector<bool> full_layer;

  std::size_t head_dim() const { return hidden / heads; }
  std::size_t patch_dim() const { return 3 * temporal_patch * patch * patch; }
  std::size_t window() const { return pos_side; }
  std::size_t merge_area() const { return merge * merge; }
};

// The official geometry, from a config accepted by ParseConfig.
VisionGeometry GeometryFromConfig(const Config& config);

// Throws std::invalid_argument when the numbers cannot describe a tower this
// code runs (head_dim not a multiple of 4, out_hidden != hidden * merge^2,
// zero sizes, layer list of the wrong length).
void ValidateGeometry(const VisionGeometry& geometry);

}  // namespace muse_glimmer::vision
