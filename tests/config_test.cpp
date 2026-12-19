// Own work (MIT). The official Muse-Glimmer-30B config is accepted and every
// single-field mutation is refused.
#include "muse_glimmer/config.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace j = gufo::json;

std::string Slurp(const char* path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error(std::string("cannot open ") + path);
  return {std::istreambuf_iterator<char>(input), {}};
}

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::size_t Count(const std::string& text, const std::string& needle) {
  std::size_t n = 0;
  for (auto at = text.find(needle); at != std::string::npos;
       at = text.find(needle, at + needle.size()))
    ++n;
  return n;
}

// Replaces the first occurrence; `needle` must exist, and when `unique` is
// set must occur exactly once so the mutation cannot silently change another
// field.
std::string Replace(std::string text, const std::string& needle,
                    const std::string& with, bool unique = true) {
  const auto count = Count(text, needle);
  Require(count >= 1, "mutation target not found: " + needle);
  Require(!unique || count == 1, "mutation target is not unique: " + needle);
  text.replace(text.find(needle), needle.size(), with);
  return text;
}

struct Mutation {
  const char* name;
  std::string needle;
  std::string with;
  bool unique;
};

bool Accepts(const std::string& text) {
  try {
    (void)muse_glimmer::ParseConfig(j::parse(text));
    return true;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

bool AcceptsGeneration(const std::string& text,
                       const muse_glimmer::TextConfig& model = {}) {
  try {
    (void)muse_glimmer::ParseGenerationConfig(j::parse(text), model);
    return true;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

}  // namespace

int main(int argc, char** argv) try {
  Require(argc == 3, "usage: config_test config.json generation_config.json");
  const auto official = Slurp(argv[1]);
  const auto config = muse_glimmer::ParseConfig(j::parse(official));
  const auto& t = config.text;

  // The accepted values are the ones plan section 0 lists.
  Require(t.layers == 52 && t.hidden == 6656 && t.heads == 32 &&
              t.kv_heads == 2 && t.head_dim == 128 && t.mlp == 19968 &&
              t.window == 2048 && t.vocab == 202048,
          "text geometry");
  Require(t.q_width() == 4096 && t.kv_width() == 256, "attention widths");
  Require(t.rms_eps == 1e-5 && t.post_norm_eps == 1e-8 &&
              t.qk_scale_factor == 3.87 &&
              t.output_multiplier == 0.19611613513818404 && t.softcap == 20.0,
          "arithmetic profile");
  Require(t.bos == 200000 && t.eos == 200001 && config.image_token == 200092 &&
              config.video_token == 200091,
          "token ids");
  Require(t.kinds.size() == 52 && t.layer_rope_theta.size() == 52,
          "layer tables");
  for (std::size_t i = 0; i < 52; ++i) {
    const bool full = i % 4 == 3;
    Require((t.kinds[i] == muse_glimmer::LayerKind::kFull) == full,
            "layer kind " + std::to_string(i));
    Require(t.UsesRope(i) == !full, "rope usage " + std::to_string(i));
  }
  const auto& v = config.vision;
  Require(v.layers == 50 && v.hidden == 1536 && v.heads == 16 &&
              v.mlp == 8960 && v.patch == 14 && v.merge == 2 &&
              v.temporal_patch == 2 && v.patch_dim() == 1176 &&
              v.max_positions == 1024 && v.kinds.size() == 50,
          "vision geometry");
  for (std::size_t i = 0; i < 50; ++i)
    Require((v.kinds[i] == muse_glimmer::VisionLayerKind::kFull) ==
                (i % 4 == 3 || i == 49),
            "vision layer kind " + std::to_string(i));
  Require(config.out_hidden == 6144 && config.projector_hidden == 4096,
          "adapter widths");

  const auto generation_text = Slurp(argv[2]);
  const auto generation =
      muse_glimmer::ParseGenerationConfig(j::parse(generation_text));
  Require(generation.eos.size() == 2 && generation.eos[0] == 200001 &&
              generation.eos[1] == 200008 && generation.top_k == 64 &&
              generation.top_p == 0.95 && generation.temperature == 1.0,
          "generation defaults");

  // The text length, padding and vision fields change together in 1.5.
  // Build its exact metadata delta from the original release fixture.
  const auto long_context = Replace(official, "131072", "1048576");
  const auto padded = Replace(long_context, "\"pad_token_id\": null",
                              "\"pad_token_id\": 200018");
  const auto v15 = Replace(
      padded, "\"vision_config\": {",
      R"("vision_config": {"use_ij_pos_encoding": true, "video_compression_ratio": 4,)");
  const auto newer = muse_glimmer::ParseConfig(j::parse(v15));
  Require(!config.text.IsV15() && newer.text.IsV15() &&
              newer.text.max_positions == 1048576,
          "model generations");
  Require(!Accepts(long_context) && !Accepts(padded) &&
              !Accepts(Replace(v15, "1048576", "131072")) &&
              !Accepts(Replace(v15, "200018", "200017")) &&
              !Accepts(Replace(v15, "\"use_ij_pos_encoding\": true",
                               "\"use_ij_pos_encoding\": false")) &&
              !Accepts(Replace(v15, "\"video_compression_ratio\": 4",
                               "\"video_compression_ratio\": 2")),
          "mixed or invalid 1.5 configuration accepted");
  const auto generation15 =
      Replace(generation_text, "\"max_length\": 131072,", "");
  Require(!AcceptsGeneration(generation15) &&
              !AcceptsGeneration(generation_text, newer.text),
          "mixed generation metadata accepted");
  Require(
      muse_glimmer::ParseGenerationConfig(j::parse(generation15), newer.text)
              .max_length == newer.text.max_positions,
      "1.5 generation length from text configuration");

  const std::vector<Mutation> mutations = {
      {"text hidden size", "\"hidden_size\": 6656", "\"hidden_size\": 6144",
       true},
      {"layer count", "\"num_hidden_layers\": 52", "\"num_hidden_layers\": 51",
       true},
      {"kv heads", "\"num_key_value_heads\": 2", "\"num_key_value_heads\": 4",
       true},
      {"attention heads", "\"num_attention_heads\": 32",
       "\"num_attention_heads\": 16", false},
      {"head dim", "\"head_dim\": 128", "\"head_dim\": 64", true},
      {"mlp width", "\"intermediate_size\": 19968",
       "\"intermediate_size\": 16384", true},
      {"sliding window", "\"sliding_window\": 2048", "\"sliding_window\": 4096",
       true},
      {"rms eps", "\"rms_norm_eps\": 1e-05", "\"rms_norm_eps\": 1e-06", true},
      {"post norm eps", "\"post_norm_eps\": 1e-08", "\"post_norm_eps\": 1e-05",
       true},
      {"qk scale", "\"qk_scale_factor\": 3.87", "\"qk_scale_factor\": 1.0",
       true},
      {"output multiplier", "\"output_multiplier\": 0.19611613513818404",
       "\"output_multiplier\": 0.2", true},
      {"softcap", "\"final_logit_softcapping\": 20.0",
       "\"final_logit_softcapping\": 30.0", true},
      {"vocab size", "\"vocab_size\": 202048", "\"vocab_size\": 202049", true},
      {"bos id", "\"bos_token_id\": 200000", "\"bos_token_id\": 1", true},
      {"text eos id", "\"eos_token_id\": 200001", "\"eos_token_id\": 200008",
       true},
      {"image token", "\"image_token_id\": 200092",
       "\"image_token_id\": 200093", true},
      {"video token", "\"video_token_id\": 200091",
       "\"video_token_id\": 200090", true},
      {"hidden activation", "\"hidden_activation\": \"silu\"",
       "\"hidden_activation\": \"gelu\"", true},
      {"tied embeddings", "\"tie_word_embeddings\": false",
       "\"tie_word_embeddings\": true", true},
      {"attention bias", "\"attention_bias\": false",
       "\"attention_bias\": true", true},
      {"text model type", "\"model_type\": \"muse_glimmer_text\"",
       "\"model_type\": \"gemma3_text\"", true},
      {"model type", "\"model_type\": \"muse_glimmer\"",
       "\"model_type\": \"muse_glimmer_x\"", true},
      {"architecture", "\"MuseGlimmerForConditionalGeneration\"",
       "\"MuseGlimmerForCausalLM\"", true},
      {"dtype", "\"dtype\": \"bfloat16\"", "\"dtype\": \"float16\"", true},
      {"rope theta", "\"rope_theta\": 500000.0,\n      \"rope_type\"",
       "\"rope_theta\": 10000.0,\n      \"rope_type\"", true},
      {"first layer type", "\"sliding_attention\"", "\"full_attention\"",
       false},
      {"first layer theta", "\"layer_rope_theta\": [\n      500000.0",
       "\"layer_rope_theta\": [\n      0", true},
      {"no-position layer gets rope", "500000.0,\n      0,",
       "500000.0,\n      500000.0,", false},
      {"unknown field", "\"dtype\": \"bfloat16\",",
       "\"dtype\": \"bfloat16\",\n  \"quantization_config\": {},", true},
      {"missing field", "\"use_cache\": true,", "", true},
      {"use cache", "\"use_cache\": true", "\"use_cache\": false", true},
      {"vision hidden", "\"hidden_size\": 1536", "\"hidden_size\": 1024", true},
      {"vision layers", "\"num_hidden_layers\": 50",
       "\"num_hidden_layers\": 49", true},
      {"vision patch", "\"patch_size\": 14", "\"patch_size\": 16", true},
      {"vision merge", "\"merge_size\": 2", "\"merge_size\": 3", true},
      {"vision first layer type", "\"window_attention\"", "\"full_attention\"",
       false},
      {"vision rope theta", "\"rope_theta\": 10000.0",
       "\"rope_theta\": 500000.0", true},
      {"vision activation", "\"hidden_act\": \"gelu\"",
       "\"hidden_act\": \"silu\"", true},
      {"projector hidden", "\"projector_hidden_size\": 4096",
       "\"projector_hidden_size\": 2048", true},
      {"out hidden", "\"out_hidden_size\": 6144", "\"out_hidden_size\": 6656",
       true},
  };
  for (const auto& m : mutations) {
    Require(!Accepts(Replace(official, m.needle, m.with, m.unique)),
            std::string("mutation accepted: ") + m.name);
  }
  Require(
      !Accepts("{}") && !Accepts("[]") && !Accepts("{\"architectures\": []}"),
      "empty configs accepted");

  const std::vector<Mutation> generation_mutations = {
      {"eos list", "200008", "200009", true},
      {"top k", "\"top_k\": 64", "\"top_k\": 40", true},
      {"top p", "\"top_p\": 0.95", "\"top_p\": 0.9", true},
      {"temperature", "\"temperature\": 1.0", "\"temperature\": 0.7", true},
      {"bos", "\"bos_token_id\": 200000", "\"bos_token_id\": 2", true},
  };
  Require(AcceptsGeneration(generation_text), "generation config refused");
  for (const auto& m : generation_mutations) {
    Require(!AcceptsGeneration(
                Replace(generation15, m.needle, m.with, m.unique), newer.text),
            std::string("1.5 generation mutation accepted: ") + m.name);
    Require(!AcceptsGeneration(
                Replace(generation_text, m.needle, m.with, m.unique)),
            std::string("generation mutation accepted: ") + m.name);
  }

  std::cout << "muse_glimmer.config ok: " << mutations.size() << " config and "
            << generation_mutations.size() << " generation mutations refused\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "FAIL: " << error.what() << "\n";
  return 1;
}
