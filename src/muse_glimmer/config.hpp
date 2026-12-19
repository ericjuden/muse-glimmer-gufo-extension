// Muse-Glimmer-30B configuration contract. Own work (MIT); the accepted values
// are read from the pinned config.json and generation_config.json of
// meta-models/Muse-Glimmer-30B at revision
// 1297fd7dfeac4598948a5d15886968435c81c2b7 and Muse-Glimmer-1.5-30B at
// 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/json.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace muse_glimmer {

// The architecture string and model type this extension accepts.
inline constexpr std::string_view kArchitecture =
    "MuseGlimmerForConditionalGeneration";

enum class LayerKind : std::uint8_t { kSliding, kFull };
enum class VisionLayerKind : std::uint8_t { kWindow, kFull };

struct TextConfig {
  std::size_t layers = 52;
  std::size_t hidden = 6656;
  std::size_t heads = 32;
  std::size_t kv_heads = 2;
  std::size_t head_dim = 128;
  std::size_t mlp = 19968;
  std::size_t vocab = 202048;
  std::size_t window = 2048;
  static constexpr std::size_t kV15MaxPositions = 1048576;
  std::size_t max_positions = 131072;
  bool IsV15() const { return max_positions == kV15MaxPositions; }
  double rms_eps = 1e-5;
  double post_norm_eps = 1e-8;
  double qk_scale_factor = 3.87;
  double output_multiplier = 0.19611613513818404;
  double softcap = 20.0;
  double rope_theta = 500000.0;
  std::int64_t bos = 200000;
  std::int64_t eos = 200001;
  // Per layer: sliding on layers 0..2 of each group of four, full on the
  // fourth. A full layer has theta 0 and applies no position embedding.
  std::vector<LayerKind> kinds;
  std::vector<double> layer_rope_theta;

  std::size_t q_width() const { return heads * head_dim; }
  std::size_t kv_width() const { return kv_heads * head_dim; }
  bool UsesRope(std::size_t layer) const {
    return layer_rope_theta.at(layer) != 0.0;
  }
};

struct VisionConfig {
  std::size_t layers = 50;
  std::size_t hidden = 1536;
  std::size_t heads = 16;
  std::size_t mlp = 8960;
  std::size_t patch = 14;
  std::size_t temporal_patch = 2;
  std::size_t merge = 2;
  std::size_t pos_height = 32;
  std::size_t pos_width = 32;
  std::size_t max_positions = 1024;
  double layer_norm_eps = 1e-5;
  double rope_theta = 10000.0;
  // Window attention except every fourth layer and the last.
  std::vector<VisionLayerKind> kinds;

  // Flattened patch: 3 channels x temporal_patch x patch x patch.
  std::size_t patch_dim() const { return 3 * temporal_patch * patch * patch; }
};

struct Config {
  TextConfig text;
  VisionConfig vision;
  std::int64_t image_token = 200092;
  std::int64_t video_token = 200091;
  std::size_t out_hidden = 6144;        // vision width after the 2x2 merge
  std::size_t projector_hidden = 4096;  // adapter width
};

struct GenerationConfig {
  std::int64_t bos = 200000;
  std::int64_t pad = 200018;
  std::vector<std::int64_t> eos;  // {200001, 200008}
  double temperature = 1.0;
  double top_p = 0.95;
  std::size_t top_k = 64;
  std::size_t max_length = 131072;
};

// Throws std::invalid_argument naming the offending field for any value, key
// or type this extension does not implement. Unknown keys are refused: a new
// field may mean a new graph.
Config ParseConfig(const gufo::json::Value& config);
GenerationConfig ParseGenerationConfig(const gufo::json::Value& generation,
                                       const TextConfig& text = {});

gufo::json::Value ReadJson(const std::filesystem::path& path);
Config ReadConfig(const std::filesystem::path& directory);
GenerationConfig ReadGenerationConfig(const std::filesystem::path& directory,
                                      const TextConfig& text);

// Cheap discovery probe: true when <directory>/config.json is accepted.
bool ProbeModel(std::string_view directory);

}  // namespace muse_glimmer
