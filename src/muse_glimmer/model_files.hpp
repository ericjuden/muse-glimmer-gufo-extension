// Adapted and modified from mecattaf/hy-memory-gufo-extension 8f420cae
// (src/hymemory/model_files.hpp, Apache-2.0; own work of the same author, MIT
// here). Changes: the Muse-Glimmer tensor roles and expected shapes for all
// 1,436 tensors, index and shard cross-checks, header-only discovery.
// See UPSTREAM.md.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "config.hpp"
#include "safetensors.hpp"

namespace muse_glimmer {

enum class Role : std::uint8_t {
  // Text, outside the layers.
  kEmbedTokens,
  kFinalNorm,
  kLmHead,
  // Text, per layer (12 tensors).
  kInputNorm,
  kQProj,
  kKProj,
  kVProj,
  kAttnGate,
  kOProj,
  kPostAttnNorm,
  kPreFfNorm,
  kGateProj,
  kUpProj,
  kDownProj,
  kPostFfNorm,
  // Vision, outside the layers.
  kVisPatchEmbed,
  kVisPositionTable,
  kVisLnPreWeight,
  kVisLnPreBias,
  kVisLnPostWeight,
  kVisLnPostBias,
  kAdapterFc1,
  kAdapterFc2,
  kVisionProjection,
  // Vision, per layer (16 tensors).
  kVisNorm1Weight,
  kVisNorm1Bias,
  kVisNorm2Weight,
  kVisNorm2Bias,
  kVisQWeight,
  kVisQBias,
  kVisKWeight,
  kVisKBias,
  kVisVWeight,
  kVisVBias,
  kVisProjWeight,
  kVisProjBias,
  kVisFc1Weight,
  kVisFc1Bias,
  kVisFc2Weight,
  kVisFc2Bias,
};

bool IsPerLayer(Role role);
bool IsVision(Role role);

struct TensorSpec {
  std::string name;
  Role role{};
  int layer = -1;                    // -1 outside the layers
  std::vector<std::uint64_t> shape;  // dtype is BF16 for every tensor

  std::uint64_t elements() const;
};

// The complete expected inventory for a config: 627 text tensors, 806 vision
// tensors in the tower and 3 in the adapter and projection (1,436 in all).
// Every tensor is BF16. Text-only q/k norms carry no weights.
std::vector<TensorSpec> ExpectedTensors(const Config& config);
std::string TensorName(Role role, int layer = -1);

struct IndexMap {
  std::vector<std::string> shards;                           // sorted, unique
  std::map<std::string, std::size_t, std::less<>> shard_of;  // name -> shards[]
  std::uint64_t total_size = 0;
  std::uint64_t total_parameters = 0;
};

// Parses model.safetensors.index.json against the expected inventory: every
// expected tensor present exactly once, no unexpected tensor, shard names
// plain `*.safetensors` files, metadata sizes equal to the sums of the shapes.
IndexMap ParseIndex(const gufo::json::Value& index, const Config& config);

// Checks one shard's header against the inventory: BF16 and the expected shape
// for every tensor, no tensor the index assigns elsewhere, and every tensor
// the index assigns here present.
void CheckShardHeader(const Config& config, const IndexMap& index,
                      std::size_t shard, const ShardHeader& header);

struct TensorLocation {
  Role role{};
  int layer = -1;
  std::vector<std::uint64_t> shape;
  std::size_t shard = 0;
  std::uint64_t offset = 0;  // absolute file offset of the first byte
  std::uint64_t bytes = 0;
};

// Opens a model directory without mapping any shard or reading any tensor.
class ModelFiles {
public:
  explicit ModelFiles(std::filesystem::path directory);
  ModelFiles(const ModelFiles&) = delete;
  ModelFiles& operator=(const ModelFiles&) = delete;

  const TensorLocation& Find(std::string_view name) const;
  const TensorLocation& Find(Role role, int layer = -1) const;
  bool Contains(std::string_view name) const;
  std::size_t tensor_count() const { return tensors_.size(); }
  const std::vector<std::filesystem::path>& shard_paths() const {
    return shard_paths_;
  }
  const Config& config() const { return config_; }
  const GenerationConfig& generation() const { return generation_; }
  const std::filesystem::path& directory() const { return directory_; }
  std::uint64_t total_tensor_bytes() const { return total_bytes_; }
  // Content identity: weights, tokenizer, template and generation config.
  // Hashes every file (about 60 GB): call on the inference host only, never in
  // the cheap discovery probe.
  const std::string& Identity() const;

private:
  std::filesystem::path directory_;
  Config config_;
  GenerationConfig generation_;
  std::vector<std::filesystem::path> shard_paths_;
  std::map<std::string, TensorLocation, std::less<>> tensors_;
  std::uint64_t total_bytes_ = 0;
  mutable std::once_flag identity_once_;
  mutable std::string identity_;
};

}  // namespace muse_glimmer
