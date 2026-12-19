// Muse-Glimmer-30B configuration contract. Own work (MIT).
#include "config.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

namespace muse_glimmer {
namespace {
namespace j = gufo::json;

[[noreturn]] void Refuse(const std::string& where, const std::string& what) {
  throw std::invalid_argument("unsupported Muse-Glimmer " + where + ": " +
                              what);
}

// Reads an object field by field and refuses members nobody asked for.
class Fields {
public:
  Fields(const j::Value& value, std::string where)
      : where_(std::move(where)), value_(value) {
    if (!value.is_object())
      Refuse(where_, "not an object");
  }
  const j::Value& Get(const std::string& key) {
    const auto* found = value_.find(key);
    if (!found)
      Refuse(where_ + "." + key, "missing");
    seen_.insert(key);
    return *found;
  }
  std::string Path(const std::string& key) const { return where_ + "." + key; }
  void Int(const std::string& key, std::int64_t expected) {
    const auto& v = Get(key);
    if (!v.is_number() || v.as_double() != static_cast<double>(expected))
      Refuse(Path(key),
             "expected " + std::to_string(expected) + ", got " + v.dump());
  }
  void Real(const std::string& key, double expected) {
    const auto& v = Get(key);
    if (!v.is_number() || v.as_double() != expected)
      Refuse(Path(key),
             "expected " + j::Value(expected).dump() + ", got " + v.dump());
  }
  void Str(const std::string& key, std::string_view expected) {
    const auto& v = Get(key);
    if (!v.is_string() || v.str() != expected)
      Refuse(Path(key),
             "expected \"" + std::string(expected) + "\", got " + v.dump());
  }
  void Bool(const std::string& key, bool expected) {
    const auto& v = Get(key);
    if (!v.is_bool() || v.as_bool() != expected)
      Refuse(Path(key),
             std::string("expected ") + (expected ? "true" : "false"));
  }
  void Null(const std::string& key) {
    if (!Get(key).is_null())
      Refuse(Path(key), "expected null");
  }
  void AnyString(const std::string& key) {
    if (!Get(key).is_string())
      Refuse(Path(key), "expected a string");
  }
  const j::Value& Array(const std::string& key, std::size_t size) {
    const auto& v = Get(key);
    if (!v.is_array() || v.size() != size)
      Refuse(Path(key), "expected an array of " + std::to_string(size));
    return v;
  }
  void Finish() const {
    for (const auto& [key, value] : value_.members())
      if (!seen_.contains(key))
        Refuse(where_, "unknown field \"" + key + "\"");
  }

private:
  std::string where_;
  const j::Value& value_;
  std::set<std::string> seen_;
};

void RopeParameters(Fields& parent, const std::string& key, double theta) {
  Fields rope(parent.Get(key), parent.Path(key));
  rope.Real("rope_theta", theta);
  rope.Str("rope_type", "default");
  rope.Finish();
}

TextConfig ParseText(const j::Value& value) {
  TextConfig t;
  Fields f(value, "text_config");
  f.Bool("attention_bias", false);
  f.Real("attention_dropout", 0.0);
  f.Int("bos_token_id", t.bos);
  f.Int("eos_token_id", t.eos);
  f.Real("final_logit_softcapping", t.softcap);
  f.Int("head_dim", static_cast<std::int64_t>(t.head_dim));
  f.Str("hidden_activation", "silu");
  f.Int("hidden_size", static_cast<std::int64_t>(t.hidden));
  f.Real("initializer_range", 0.02);
  f.Int("intermediate_size", static_cast<std::int64_t>(t.mlp));
  if (value.member_double("max_position_embeddings", 0) ==
      TextConfig::kV15MaxPositions)
    t.max_positions = TextConfig::kV15MaxPositions;
  f.Int("max_position_embeddings", static_cast<std::int64_t>(t.max_positions));
  f.Str("model_type", "muse_glimmer_text");
  f.Int("num_attention_heads", static_cast<std::int64_t>(t.heads));
  f.Int("num_hidden_layers", static_cast<std::int64_t>(t.layers));
  f.Int("num_key_value_heads", static_cast<std::int64_t>(t.kv_heads));
  f.Real("output_multiplier", t.output_multiplier);
  if (t.IsV15())
    f.Int("pad_token_id", 200018);
  else
    f.Null("pad_token_id");
  f.Real("post_norm_eps", t.post_norm_eps);
  f.Real("qk_scale_factor", t.qk_scale_factor);
  f.Real("rms_norm_eps", t.rms_eps);
  f.Int("sliding_window", static_cast<std::int64_t>(t.window));
  f.Bool("tie_word_embeddings", false);
  f.Bool("use_cache", true);
  f.Int("vocab_size", static_cast<std::int64_t>(t.vocab));
  RopeParameters(f, "rope_parameters", t.rope_theta);
  const auto& types = f.Array("layer_types", t.layers);
  const auto& thetas = f.Array("layer_rope_theta", t.layers);
  for (std::size_t i = 0; i < t.layers; ++i) {
    const bool full = i % 4 == 3;
    const auto& type = types.items()[i];
    if (!type.is_string() ||
        type.str() != (full ? "full_attention" : "sliding_attention"))
      Refuse("text_config.layer_types[" + std::to_string(i) + "]",
             "expected the [sliding x3, full] pattern");
    const auto& theta = thetas.items()[i];
    const double want = full ? 0.0 : t.rope_theta;
    if (!theta.is_number() || theta.as_double() != want)
      Refuse("text_config.layer_rope_theta[" + std::to_string(i) + "]",
             "expected " + j::Value(want).dump());
    t.kinds.push_back(full ? LayerKind::kFull : LayerKind::kSliding);
    t.layer_rope_theta.push_back(want);
  }
  f.Finish();
  if (t.heads * t.head_dim != 4096 || t.kv_heads * t.head_dim != 256)
    Refuse("text_config", "attention widths");
  return t;
}

VisionConfig ParseVision(const j::Value& value, bool v15) {
  VisionConfig v;
  Fields f(value, "vision_config");
  f.Str("hidden_act", "gelu");
  f.Int("hidden_size", static_cast<std::int64_t>(v.hidden));
  f.Int("intermediate_size", static_cast<std::int64_t>(v.mlp));
  f.Real("layer_norm_eps", v.layer_norm_eps);
  f.Int("max_position_embeddings", static_cast<std::int64_t>(v.max_positions));
  f.Int("merge_size", static_cast<std::int64_t>(v.merge));
  f.Str("model_type", "muse_glimmer_vision");
  f.Int("num_attention_heads", static_cast<std::int64_t>(v.heads));
  f.Int("num_hidden_layers", static_cast<std::int64_t>(v.layers));
  f.Int("patch_size", static_cast<std::int64_t>(v.patch));
  f.Int("patch_temporal", static_cast<std::int64_t>(v.temporal_patch));
  f.Int("pos_emb_height", static_cast<std::int64_t>(v.pos_height));
  f.Int("pos_emb_width", static_cast<std::int64_t>(v.pos_width));
  RopeParameters(f, "rope_parameters", v.rope_theta);
  if (v15) {
    // MakeVisionPlan already indexes the learned position table by (row,
    // column). Compression applies only to video, which the runner refuses.
    f.Bool("use_ij_pos_encoding", true);
    f.Int("video_compression_ratio", 4);
  }
  const auto& types = f.Array("layer_types", v.layers);
  for (std::size_t i = 0; i < v.layers; ++i) {
    const bool full = i % 4 == 3 || i + 1 == v.layers;
    const auto& type = types.items()[i];
    if (!type.is_string() ||
        type.str() != (full ? "full_attention" : "window_attention"))
      Refuse(
          "vision_config.layer_types[" + std::to_string(i) + "]",
          "expected window attention except every fourth layer and the last");
    v.kinds.push_back(full ? VisionLayerKind::kFull : VisionLayerKind::kWindow);
  }
  f.Finish();
  return v;
}

}  // namespace

Config ParseConfig(const j::Value& config) {
  Config c;
  Fields f(config, "config");
  const auto& architectures = f.Get("architectures");
  if (!architectures.is_array() || architectures.size() != 1 ||
      !architectures.items()[0].is_string() ||
      architectures.items()[0].str() != kArchitecture)
    Refuse("config.architectures",
           "expected [\"" + std::string(kArchitecture) + "\"]");
  f.Str("dtype", "bfloat16");
  f.Int("image_token_id", c.image_token);
  f.Str("model_type", "muse_glimmer");
  f.Int("out_hidden_size", static_cast<std::int64_t>(c.out_hidden));
  f.Str("projector_hidden_act", "gelu");
  f.Int("projector_hidden_size", static_cast<std::int64_t>(c.projector_hidden));
  f.AnyString("transformers_version");
  f.Int("video_token_id", c.video_token);
  c.text = ParseText(f.Get("text_config"));
  c.vision = ParseVision(f.Get("vision_config"), c.text.IsV15());
  f.Finish();
  if (c.vision.hidden * c.vision.merge * c.vision.merge != c.out_hidden)
    Refuse("config.out_hidden_size", "does not equal the merged vision width");
  return c;
}

GenerationConfig ParseGenerationConfig(const j::Value& generation,
                                       const TextConfig& text) {
  GenerationConfig g;
  Fields f(generation, "generation_config");
  f.Int("bos_token_id", g.bos);
  f.Int("pad_token_id", g.pad);
  f.Bool("do_sample", true);
  f.Real("temperature", g.temperature);
  f.Real("top_p", g.top_p);
  f.Int("top_k", static_cast<std::int64_t>(g.top_k));
  // 1.5 omits max_length. Use the architecture limit here, leaving the
  // runner's separate allocation limits intact.
  if (text.IsV15())
    g.max_length = text.max_positions;
  else
    f.Int("max_length", static_cast<std::int64_t>(g.max_length));
  const auto& eos = f.Get("eos_token_id");
  if (!eos.is_array() || eos.size() != 2 || !eos.items()[0].is_number() ||
      !eos.items()[1].is_number() || eos.items()[0].as_double() != 200001.0 ||
      eos.items()[1].as_double() != 200008.0)
    Refuse("generation_config.eos_token_id", "expected [200001, 200008]");
  g.eos = {200001, 200008};
  f.Finish();
  return g;
}

j::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  constexpr std::size_t limit = 32U << 20U;
  std::string text;
  std::array<char, 8192> block{};
  while (input.read(block.data(), block.size()) || input.gcount()) {
    if (text.size() + static_cast<std::size_t>(input.gcount()) > limit)
      throw std::invalid_argument("oversized model metadata " + path.string());
    text.append(block.data(), static_cast<std::size_t>(input.gcount()));
  }
  if (input.bad())
    throw std::runtime_error("cannot read " + path.string());
  return j::parse(text);
}

Config ReadConfig(const std::filesystem::path& directory) {
  return ParseConfig(ReadJson(directory / "config.json"));
}

GenerationConfig ReadGenerationConfig(const std::filesystem::path& directory,
                                      const TextConfig& text) {
  return ParseGenerationConfig(ReadJson(directory / "generation_config.json"),
                               text);
}

bool ProbeModel(std::string_view directory) {
  try {
    (void)ReadConfig(std::filesystem::path(directory));
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

}  // namespace muse_glimmer
