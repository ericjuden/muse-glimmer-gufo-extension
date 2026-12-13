// What the Muse-Glimmer HIP engine uploads and how much device memory it
// claims. Own work (MIT). HIP-free: the plan and the memory table are
// CPU-tested by muse_glimmer.engine_plan; the device model (device_model.hip)
// executes the plan.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "muse_glimmer/config.hpp"
#include "muse_glimmer/model_files.hpp"

namespace muse_glimmer {

// One text tensor: copied unchanged (BF16) from `shards[shard]` at the
// absolute file `offset`, `bytes` long.
struct UploadItem {
  std::string name;
  Role role{};
  int layer = -1;
  std::vector<std::uint64_t> shape;
  std::size_t shard = 0;
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;
};

// The per-layer roles in upload order (12 tensors; the q/k norms carry no
// weights).
inline constexpr Role kLayerRoles[] = {
    Role::kInputNorm,    Role::kQProj,     Role::kKProj,     Role::kVProj,
    Role::kAttnGate,     Role::kOProj,     Role::kPostAttnNorm,
    Role::kPreFfNorm,    Role::kGateProj,  Role::kUpProj,    Role::kDownProj,
    Role::kPostFfNorm};
inline constexpr std::size_t kTensorsPerLayer =
    sizeof(kLayerRoles) / sizeof(kLayerRoles[0]);

struct UploadPlan {
  TextConfig text;
  std::vector<std::filesystem::path> shards;
  std::vector<std::uint64_t> shard_sizes;
  // Embedding, then layers 0..L-1 in kLayerRoles order, final norm, head.
  // Without a head tensor (tied embeddings, test models only) the head is
  // the embedding and has no item.
  std::vector<UploadItem> items;
  bool head_tied = false;
  std::uint64_t weight_bytes = 0;

  const UploadItem& Find(Role role, int layer = -1) const;
};

// Expected shape of a text tensor for `text`'s dimensions.
std::vector<std::uint64_t> TextShape(const TextConfig& text, Role role);

// The 627 text tensors of the official checkpoint (52 x 12 + embedding,
// final norm, head), from discovery that read only the shard headers. Vision
// tensors are not part of the plan. Throws std::invalid_argument when a
// tensor is missing or its shape, dtype or extent disagrees.
UploadPlan PlanTextUpload(const ModelFiles& files);

// A single-file safetensors model with the same tensor names and the
// dimensions of `text` (test fixtures). `allow_tied_head`: a missing
// lm_head.weight reuses the embedding.
UploadPlan PlanTextUpload(const std::filesystem::path& safetensors,
                          const TextConfig& text, bool allow_tied_head);

// Device bytes the engine allocates, by part (arithmetic; device_model and
// the executor allocate exactly these buffers, rounded up by the allocator).
struct MemoryPlan {
  std::size_t context = 0;
  std::size_t chunk_rows = 0;
  std::uint64_t weights = 0;
  std::uint64_t kv_cache = 0;
  std::uint64_t rope_tables = 0;
  std::uint64_t activations = 0;     // chunk_rows x per-row layer scratch
  std::uint64_t scores = 0;          // chunk_rows x heads x context BF16
  std::uint64_t repeated_values = 0;  // one-query PV layout, context keys
  std::uint64_t blas_workspace = 0;
  std::uint64_t logits = 0;          // head rows per batch, BF16 + FP32
  std::uint64_t kept_rows = 0;       // context rows when every row is kept
  std::uint64_t total() const;
};

inline constexpr std::size_t kDefaultContext = 8192;
inline constexpr std::size_t kMaxContext = 32768;
inline constexpr std::size_t kHeadBatchRows = 32;
inline constexpr std::uint64_t kBlasWorkspaceBytes = 80ULL << 20U;

MemoryPlan PlanDeviceMemory(const TextConfig& text, std::uint64_t weight_bytes,
                            std::size_t context, std::size_t chunk_rows,
                            bool keep_all_rows);

// A short table for the load log, one part per line, bytes and GB.
std::string DescribeMemory(const MemoryPlan& plan);

}  // namespace muse_glimmer
