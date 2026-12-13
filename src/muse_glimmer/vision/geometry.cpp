// Muse-Glimmer vision geometry. Own work (MIT).
#include "geometry.hpp"

#include <stdexcept>
#include <string>

namespace muse_glimmer::vision {

VisionGeometry GeometryFromConfig(const Config& config) {
  VisionGeometry g;
  const auto& v = config.vision;
  g.layers = v.layers;
  g.hidden = v.hidden;
  g.heads = v.heads;
  g.mlp = v.mlp;
  g.patch = v.patch;
  g.temporal_patch = v.temporal_patch;
  g.merge = v.merge;
  g.pos_side = v.pos_height;
  g.out_hidden = config.out_hidden;
  g.projector = config.projector_hidden;
  g.text_hidden = config.text.hidden;
  g.layer_norm_eps = v.layer_norm_eps;
  g.rope_theta = v.rope_theta;
  g.feature_norm_eps = config.text.rms_eps;
  g.full_layer.clear();
  for (const auto kind : v.kinds)
    g.full_layer.push_back(kind == VisionLayerKind::kFull);
  if (v.pos_height != v.pos_width)
    throw std::invalid_argument(
        "Muse-Glimmer vision: non-square position table");
  ValidateGeometry(g);
  return g;
}

void ValidateGeometry(const VisionGeometry& g) {
  auto refuse = [](const std::string& what) {
    throw std::invalid_argument("Muse-Glimmer vision geometry: " + what);
  };
  if (!g.layers || !g.hidden || !g.heads || !g.mlp || !g.patch ||
      !g.temporal_patch || !g.merge || !g.pos_side || !g.projector ||
      !g.text_hidden)
    refuse("a size is zero");
  if (g.hidden % g.heads != 0 || g.head_dim() % 4 != 0)
    refuse("head_dim must divide hidden and be a multiple of 4 (2-D RoPE)");
  if (g.out_hidden != g.hidden * g.merge * g.merge)
    refuse("out_hidden must equal hidden * merge^2");
  if (g.full_layer.size() != g.layers)
    refuse("one attention kind per layer is required");
  if (!(g.layer_norm_eps > 0) || !(g.feature_norm_eps > 0) ||
      !(g.rope_theta > 0))
    refuse("eps and theta must be positive");
}

}  // namespace muse_glimmer::vision
