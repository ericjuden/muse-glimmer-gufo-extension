// Test-only loader for the tiny random Muse-Glimmer of tests/fixtures/tiny
// (written by tools/reference/make_tiny.py). Own work (MIT). The official
// config parser refuses every value but the released ones, so the tiny
// model's text dimensions are read here, leniently, and never by a provider.
#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>

#include "muse_glimmer/config.hpp"
#include "muse_glimmer/hip/upload_plan.hpp"

namespace muse_glimmer::testing {

struct TinyModel {
  TextConfig text;
  bool tied = false;
  std::filesystem::path weights;
};

inline TinyModel ReadTinyModel(const std::filesystem::path& model_directory) {
  const auto config = ReadJson(model_directory / "config.json");
  const auto* text_value = config.find("text_config");
  const auto& tc = text_value ? *text_value : config;
  const auto number = [&](const char* key) {
    const auto* v = tc.find(key);
    if (!v || !v->is_number())
      throw std::runtime_error(std::string("tiny config: missing ") + key);
    return v->as_double();
  };
  const auto size = [&](const char* key) {
    return static_cast<std::size_t>(number(key));
  };
  TinyModel tiny;
  auto& t = tiny.text;
  t.layers = size("num_hidden_layers");
  t.hidden = size("hidden_size");
  t.heads = size("num_attention_heads");
  t.kv_heads = size("num_key_value_heads");
  t.head_dim = size("head_dim");
  t.mlp = size("intermediate_size");
  t.vocab = size("vocab_size");
  t.window = size("sliding_window");
  t.rms_eps = number("rms_norm_eps");
  t.post_norm_eps = number("post_norm_eps");
  t.qk_scale_factor = number("qk_scale_factor");
  t.output_multiplier = number("output_multiplier");
  t.softcap = number("final_logit_softcapping");
  const auto* rope = tc.find("rope_parameters");
  if (!rope || !rope->find("rope_theta"))
    throw std::runtime_error("tiny config: missing rope_parameters");
  t.rope_theta = rope->find("rope_theta")->as_double();
  const auto* types = tc.find("layer_types");
  const auto* thetas = tc.find("layer_rope_theta");
  if (!types || !thetas || types->size() != t.layers ||
      thetas->size() != t.layers)
    throw std::runtime_error("tiny config: layer_types/layer_rope_theta");
  t.kinds.clear();
  t.layer_rope_theta.clear();
  for (std::size_t i = 0; i < t.layers; ++i) {
    const auto& type = types->items()[i].str();
    if (type == "sliding_attention")
      t.kinds.push_back(LayerKind::kSliding);
    else if (type == "full_attention")
      t.kinds.push_back(LayerKind::kFull);
    else
      throw std::runtime_error("tiny config: layer type " + type);
    t.layer_rope_theta.push_back(thetas->items()[i].as_double());
  }
  if (const auto* tie = tc.find("tie_word_embeddings"); tie && tie->is_bool())
    tiny.tied = tie->as_bool();
  if (const auto* tie = config.find("tie_word_embeddings");
      tie && tie->is_bool())
    tiny.tied = tiny.tied || tie->as_bool();
  tiny.weights = model_directory / "model.safetensors";
  return tiny;
}

inline UploadPlan TinyPlan(const TinyModel& tiny) {
  return PlanTextUpload(tiny.weights, tiny.text, tiny.tied);
}

}  // namespace muse_glimmer::testing
