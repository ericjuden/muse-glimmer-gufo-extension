// Adapted and modified from mecattaf/hy-memory-gufo-extension 8f420cae
// (src/hymemory/model_files.cpp, Apache-2.0; own work of the same author, MIT
// here). See model_files.hpp and UPSTREAM.md.
#include "model_files.hpp"

#include <algorithm>
#include <gufo/ext/crypto.hpp>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>

namespace muse_glimmer {
namespace {

using gufo::safetensors::Dtype;

[[noreturn]] void Bad(const std::string& message) {
  throw std::invalid_argument("Muse-Glimmer weights: " + message);
}

std::string ShapeText(const std::vector<std::uint64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

struct RoleName {
  Role role;
  const char* pattern;  // %d is the layer index
};

constexpr RoleName kNames[] = {
    {Role::kEmbedTokens, "model.language_model.embed_tokens.weight"},
    {Role::kFinalNorm, "model.language_model.norm.weight"},
    {Role::kLmHead, "lm_head.weight"},
    {Role::kInputNorm, "model.language_model.layers.%d.input_layernorm.weight"},
    {Role::kQProj, "model.language_model.layers.%d.self_attn.q_proj.weight"},
    {Role::kKProj, "model.language_model.layers.%d.self_attn.k_proj.weight"},
    {Role::kVProj, "model.language_model.layers.%d.self_attn.v_proj.weight"},
    {Role::kAttnGate,
     "model.language_model.layers.%d.self_attn.gate_proj.weight"},
    {Role::kOProj, "model.language_model.layers.%d.self_attn.o_proj.weight"},
    {Role::kPostAttnNorm,
     "model.language_model.layers.%d.post_attention_layernorm.weight"},
    {Role::kPreFfNorm,
     "model.language_model.layers.%d.pre_feedforward_layernorm.weight"},
    {Role::kGateProj, "model.language_model.layers.%d.mlp.gate_proj.weight"},
    {Role::kUpProj, "model.language_model.layers.%d.mlp.up_proj.weight"},
    {Role::kDownProj, "model.language_model.layers.%d.mlp.down_proj.weight"},
    {Role::kPostFfNorm,
     "model.language_model.layers.%d.post_feedforward_layernorm.weight"},
    {Role::kVisPatchEmbed,
     "model.vision_tower.patch_embedder.patch_embedding.weight"},
    {Role::kVisPositionTable,
     "model.vision_tower.patch_embedder.position_embedding_table.weight"},
    {Role::kVisLnPreWeight, "model.vision_tower.ln_pre.weight"},
    {Role::kVisLnPreBias, "model.vision_tower.ln_pre.bias"},
    {Role::kVisLnPostWeight, "model.vision_tower.ln_post.weight"},
    {Role::kVisLnPostBias, "model.vision_tower.ln_post.bias"},
    {Role::kAdapterFc1, "model.vision_adapter.fc1.weight"},
    {Role::kAdapterFc2, "model.vision_adapter.fc2.weight"},
    {Role::kVisionProjection, "model.vision_projection.weight"},
    {Role::kVisNorm1Weight, "model.vision_tower.layers.%d.norm1.weight"},
    {Role::kVisNorm1Bias, "model.vision_tower.layers.%d.norm1.bias"},
    {Role::kVisNorm2Weight, "model.vision_tower.layers.%d.norm2.weight"},
    {Role::kVisNorm2Bias, "model.vision_tower.layers.%d.norm2.bias"},
    {Role::kVisQWeight, "model.vision_tower.layers.%d.attn.q_proj.weight"},
    {Role::kVisQBias, "model.vision_tower.layers.%d.attn.q_proj.bias"},
    {Role::kVisKWeight, "model.vision_tower.layers.%d.attn.k_proj.weight"},
    {Role::kVisKBias, "model.vision_tower.layers.%d.attn.k_proj.bias"},
    {Role::kVisVWeight, "model.vision_tower.layers.%d.attn.v_proj.weight"},
    {Role::kVisVBias, "model.vision_tower.layers.%d.attn.v_proj.bias"},
    {Role::kVisProjWeight, "model.vision_tower.layers.%d.attn.proj.weight"},
    {Role::kVisProjBias, "model.vision_tower.layers.%d.attn.proj.bias"},
    {Role::kVisFc1Weight, "model.vision_tower.layers.%d.mlp.fc1.weight"},
    {Role::kVisFc1Bias, "model.vision_tower.layers.%d.mlp.fc1.bias"},
    {Role::kVisFc2Weight, "model.vision_tower.layers.%d.mlp.fc2.weight"},
    {Role::kVisFc2Bias, "model.vision_tower.layers.%d.mlp.fc2.bias"},
};

std::vector<std::uint64_t> Shape(std::initializer_list<std::size_t> dims) {
  return {dims.begin(), dims.end()};
}

std::vector<std::uint64_t> ExpectedShape(const Config& c, Role role) {
  const auto& t = c.text;
  const auto& v = c.vision;
  switch (role) {
    case Role::kEmbedTokens:
    case Role::kLmHead:
      return Shape({t.vocab, t.hidden});
    case Role::kFinalNorm:
    case Role::kInputNorm:
    case Role::kPostAttnNorm:
    case Role::kPreFfNorm:
    case Role::kPostFfNorm:
      return Shape({t.hidden});
    case Role::kQProj:
    case Role::kAttnGate:
      return Shape({t.q_width(), t.hidden});
    case Role::kKProj:
    case Role::kVProj:
      return Shape({t.kv_width(), t.hidden});
    case Role::kOProj:
      return Shape({t.hidden, t.q_width()});
    case Role::kGateProj:
    case Role::kUpProj:
      return Shape({t.mlp, t.hidden});
    case Role::kDownProj:
      return Shape({t.hidden, t.mlp});
    case Role::kVisPatchEmbed:
      return Shape({v.hidden, v.patch_dim()});
    case Role::kVisPositionTable:
      return Shape({v.max_positions, v.hidden});
    case Role::kVisLnPreWeight:
    case Role::kVisLnPreBias:
    case Role::kVisLnPostWeight:
    case Role::kVisLnPostBias:
    case Role::kVisNorm1Weight:
    case Role::kVisNorm1Bias:
    case Role::kVisNorm2Weight:
    case Role::kVisNorm2Bias:
    case Role::kVisQBias:
    case Role::kVisKBias:
    case Role::kVisVBias:
    case Role::kVisProjBias:
    case Role::kVisFc2Bias:
      return Shape({v.hidden});
    case Role::kAdapterFc1:
      return Shape({c.projector_hidden, c.out_hidden});
    case Role::kAdapterFc2:
      return Shape({c.projector_hidden, c.projector_hidden});
    case Role::kVisionProjection:
      return Shape({t.hidden, c.projector_hidden});
    case Role::kVisQWeight:
    case Role::kVisKWeight:
    case Role::kVisVWeight:
    case Role::kVisProjWeight:
      return Shape({v.hidden, v.hidden});
    case Role::kVisFc1Weight:
      return Shape({v.mlp, v.hidden});
    case Role::kVisFc1Bias:
      return Shape({v.mlp});
    case Role::kVisFc2Weight:
      return Shape({v.hidden, v.mlp});
  }
  Bad("unknown role");
}

constexpr std::uint64_t kBytesPerElement = 2;  // BF16

}  // namespace

bool IsPerLayer(Role role) {
  return (role >= Role::kInputNorm && role <= Role::kPostFfNorm) ||
         role >= Role::kVisNorm1Weight;
}

bool IsVision(Role role) {
  return role >= Role::kVisPatchEmbed;
}

std::uint64_t TensorSpec::elements() const {
  std::uint64_t n = 1;
  for (const auto d : shape)
    n *= d;
  return n;
}

std::string TensorName(Role role, int layer) {
  for (const auto& entry : kNames) {
    if (entry.role != role)
      continue;
    std::string text = entry.pattern;
    const auto at = text.find("%d");
    if (at != std::string::npos)
      text.replace(at, 2, std::to_string(layer));
    return text;
  }
  Bad("unknown role");
}

std::vector<TensorSpec> ExpectedTensors(const Config& config) {
  std::vector<TensorSpec> result;
  for (const auto& entry : kNames) {
    const Role role = entry.role;
    std::size_t layers = 1;
    if (IsPerLayer(role))
      layers = IsVision(role) ? config.vision.layers : config.text.layers;
    for (std::size_t i = 0; i < layers; ++i) {
      const int layer = IsPerLayer(role) ? static_cast<int>(i) : -1;
      result.push_back(
          {TensorName(role, layer), role, layer, ExpectedShape(config, role)});
    }
  }
  return result;
}

IndexMap ParseIndex(const gufo::json::Value& index, const Config& config) {
  IndexMap result;
  const auto* weights = index.find("weight_map");
  if (!weights || !weights->is_object())
    Bad("index has no weight_map");
  std::set<std::string> shard_names;
  std::map<std::string, std::string, std::less<>> assigned;
  for (const auto& [name, value] : weights->members()) {
    if (!value.is_string())
      Bad("invalid shard for " + name);
    const std::filesystem::path relative(value.str());
    if (relative.has_parent_path() || relative.extension() != ".safetensors" ||
        relative.filename().string() != value.str())
      Bad("invalid shard name " + value.str());
    if (!assigned.emplace(name, value.str()).second)
      Bad("duplicate tensor " + name);
    shard_names.insert(value.str());
  }
  const auto expected = ExpectedTensors(config);
  std::set<std::string, std::less<>> expected_names;
  std::uint64_t parameters = 0;
  for (const auto& spec : expected) {
    expected_names.insert(spec.name);
    parameters += spec.elements();
    if (!assigned.contains(spec.name))
      Bad("index is missing " + spec.name);
  }
  for (const auto& [name, shard] : assigned)
    if (!expected_names.contains(name))
      Bad("index names an unexpected tensor " + name);
  result.shards.assign(shard_names.begin(), shard_names.end());
  for (const auto& [name, shard] : assigned)
    result.shard_of.emplace(name, std::lower_bound(result.shards.begin(),
                                                   result.shards.end(), shard) -
                                      result.shards.begin());
  result.total_parameters = parameters;
  result.total_size = parameters * kBytesPerElement;
  const auto* metadata = index.find("metadata");
  if (metadata) {
    if (!metadata->is_object())
      Bad("index metadata is not an object");
    // The 12-shard 1.5 index publishes total_size only. Validate any
    // advertised count against the inventory, as for the original index.
    const bool require_count =
        !config.text.IsV15() || metadata->find("total_parameters");
    if ((require_count && metadata->member_double("total_parameters", -1.0) !=
                              static_cast<double>(parameters)) ||
        metadata->member_double("total_size", -1.0) !=
            static_cast<double>(result.total_size))
      Bad("index metadata totals differ from the expected tensor sizes");
  }
  return result;
}

void CheckShardHeader(const Config& config, const IndexMap& index,
                      std::size_t shard, const ShardHeader& header) {
  if (shard >= index.shards.size())
    Bad("no such shard");
  const auto expected = ExpectedTensors(config);
  std::map<std::string, const TensorSpec*, std::less<>> by_name;
  for (const auto& spec : expected)
    by_name.emplace(spec.name, &spec);
  std::set<std::string, std::less<>> present;
  for (const auto& tensor : header.header.tensors) {
    const auto spec = by_name.find(tensor.name);
    if (spec == by_name.end())
      Bad(index.shards[shard] + " holds an unexpected tensor " + tensor.name);
    if (index.shard_of.at(tensor.name) != shard)
      Bad(tensor.name + " is in " + index.shards[shard] +
          " but the index assigns another shard");
    if (tensor.dtype != Dtype::kBF16)
      Bad(tensor.name + " is not BF16");
    if (tensor.shape != spec->second->shape)
      Bad(tensor.name + " has shape " + ShapeText(tensor.shape) +
          ", expected " + ShapeText(spec->second->shape));
    if (tensor.end - tensor.begin !=
        spec->second->elements() * kBytesPerElement)
      Bad(tensor.name + " has the wrong byte length");
    if (!present.insert(tensor.name).second)
      Bad("duplicate tensor " + tensor.name);
  }
  for (const auto& [name, owner] : index.shard_of)
    if (owner == shard && !present.contains(name))
      Bad(index.shards[shard] + " lacks " + name);
}

ModelFiles::ModelFiles(std::filesystem::path directory)
    : directory_(std::move(directory)),
      config_(ReadConfig(directory_)),
      generation_(ReadGenerationConfig(directory_, config_.text)) {
  const auto index_path = directory_ / "model.safetensors.index.json";
  if (!std::filesystem::exists(index_path))
    Bad("model.safetensors.index.json is missing");
  const auto index = ParseIndex(ReadJson(index_path), config_);
  const auto expected = ExpectedTensors(config_);
  std::map<std::string, const TensorSpec*, std::less<>> by_name;
  for (const auto& spec : expected)
    by_name.emplace(spec.name, &spec);
  for (std::size_t shard = 0; shard < index.shards.size(); ++shard) {
    const auto path = directory_ / index.shards[shard];
    const auto header = ReadShardHeader(path);
    CheckShardHeader(config_, index, shard, header);
    shard_paths_.push_back(path);
    for (const auto& tensor : header.header.tensors) {
      // CheckShardHeader accepted only expected names.
      const auto& spec = *by_name.at(tensor.name);
      TensorLocation location;
      location.role = spec.role;
      location.layer = spec.layer;
      location.shape = tensor.shape;
      location.shard = shard;
      location.offset = FileOffset(header, tensor);
      location.bytes = tensor.end - tensor.begin;
      total_bytes_ += location.bytes;
      tensors_.emplace(tensor.name, std::move(location));
    }
  }
  if (tensors_.size() != expected.size())
    Bad("tensor count differs from the expected inventory");
}

const TensorLocation& ModelFiles::Find(std::string_view name) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end())
    throw std::invalid_argument("missing model tensor " + std::string(name));
  return found->second;
}

const TensorLocation& ModelFiles::Find(Role role, int layer) const {
  return Find(TensorName(role, layer));
}

bool ModelFiles::Contains(std::string_view name) const {
  return tensors_.contains(name);
}

const std::string& ModelFiles::Identity() const {
  std::call_once(identity_once_, [&] {
    std::vector<std::filesystem::path> paths = shard_paths_;
    for (const char* name :
         {"config.json", "tokenizer.json", "tokenizer_config.json",
          "chat_template.jinja", "generation_config.json",
          "processor_config.json"}) {
      const auto path = directory_ / name;
      if (std::filesystem::exists(path))
        paths.push_back(path);
    }
    std::sort(paths.begin(), paths.end());
    gufo::crypto::Sha256Hasher hasher;
    for (const auto& path : paths) {
      const auto record = path.filename().string() + ":" +
                          gufo::crypto::Sha256FileHex(path) + "\n";
      hasher.Update(std::span(
          reinterpret_cast<const std::uint8_t*>(record.data()), record.size()));
    }
    identity_ = hasher.FinishHex();
  });
  return identity_;
}

}  // namespace muse_glimmer
