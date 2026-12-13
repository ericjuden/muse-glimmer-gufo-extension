// Own work (MIT). See upload_plan.hpp.
#include "muse_glimmer/hip/upload_plan.hpp"

#include <cstdio>
#include <set>
#include <stdexcept>
#include <utility>

#include "muse_glimmer/hip/kv_layout.hpp"
#include "muse_glimmer/safetensors.hpp"

namespace muse_glimmer {
namespace {

[[noreturn]] void Bad(const std::string& message) {
  throw std::invalid_argument("Muse-Glimmer upload plan: " + message);
}

std::string ShapeText(const std::vector<std::uint64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

void CheckText(const TextConfig& t) {
  if (!t.layers || !t.hidden || !t.heads || !t.kv_heads || !t.head_dim ||
      !t.mlp || !t.vocab || t.heads % t.kv_heads || t.head_dim % 2 ||
      t.kinds.size() != t.layers || t.layer_rope_theta.size() != t.layers)
    Bad("inconsistent text dimensions");
  for (std::size_t i = 0; i < t.layers; ++i)
    if (t.kinds[i] == LayerKind::kSliding && t.window == 0)
      Bad("sliding layer without a window");
}

// Order: embedding, layers in kLayerRoles order, final norm, head.
std::vector<std::pair<Role, int>> Order(const TextConfig& t) {
  std::vector<std::pair<Role, int>> order;
  order.emplace_back(Role::kEmbedTokens, -1);
  for (std::size_t l = 0; l < t.layers; ++l)
    for (const auto role : kLayerRoles)
      order.emplace_back(role, static_cast<int>(l));
  order.emplace_back(Role::kFinalNorm, -1);
  order.emplace_back(Role::kLmHead, -1);
  return order;
}

std::uint64_t Elements(const std::vector<std::uint64_t>& shape) {
  std::uint64_t n = 1;
  for (const auto d : shape)
    n *= d;
  return n;
}

}  // namespace

const UploadItem& UploadPlan::Find(Role role, int layer) const {
  for (const auto& item : items)
    if (item.role == role && item.layer == layer)
      return item;
  if (role == Role::kLmHead && head_tied)
    return Find(Role::kEmbedTokens);
  Bad("no item for " + TensorName(role, layer));
}

std::vector<std::uint64_t> TextShape(const TextConfig& t, Role role) {
  const auto q = std::uint64_t(t.heads) * t.head_dim;
  const auto kv = std::uint64_t(t.kv_heads) * t.head_dim;
  switch (role) {
    case Role::kEmbedTokens:
    case Role::kLmHead:
      return {t.vocab, t.hidden};
    case Role::kFinalNorm:
    case Role::kInputNorm:
    case Role::kPostAttnNorm:
    case Role::kPreFfNorm:
    case Role::kPostFfNorm:
      return {t.hidden};
    case Role::kQProj:
    case Role::kAttnGate:
      return {q, t.hidden};
    case Role::kKProj:
    case Role::kVProj:
      return {kv, t.hidden};
    case Role::kOProj:
      return {t.hidden, q};
    case Role::kGateProj:
    case Role::kUpProj:
      return {t.mlp, t.hidden};
    case Role::kDownProj:
      return {t.hidden, t.mlp};
    default:
      break;
  }
  Bad("not a text role: " + TensorName(role, 0));
}

UploadPlan PlanTextUpload(const ModelFiles& files) {
  UploadPlan plan;
  plan.text = files.config().text;
  CheckText(plan.text);
  plan.shards = files.shard_paths();
  for (const auto& path : plan.shards) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error)
      Bad("cannot size " + path.filename().string());
    plan.shard_sizes.push_back(size);
  }
  for (const auto& [role, layer] : Order(plan.text)) {
    const auto& location = files.Find(role, layer);
    UploadItem item{TensorName(role, layer), role,           layer,
                    location.shape,          location.shard, location.offset,
                    location.bytes};
    if (item.shape != TextShape(plan.text, role))
      Bad(item.name + " has shape " + ShapeText(item.shape));
    if (item.bytes != Elements(item.shape) * 2U)
      Bad(item.name + " is not BF16-sized");
    if (item.shard >= plan.shards.size() ||
        item.offset > plan.shard_sizes[item.shard] ||
        item.bytes > plan.shard_sizes[item.shard] - item.offset)
      Bad(item.name + " lies outside its shard");
    plan.weight_bytes += item.bytes;
    plan.items.push_back(std::move(item));
  }
  return plan;
}

UploadPlan PlanTextUpload(const std::filesystem::path& safetensors,
                          const TextConfig& text, bool allow_tied_head) {
  UploadPlan plan;
  plan.text = text;
  CheckText(plan.text);
  const auto shard = ReadShardHeader(safetensors);
  plan.shards = {safetensors};
  plan.shard_sizes = {shard.file_size};
  std::set<std::string> seen;
  for (const auto& [role, layer] : Order(plan.text)) {
    const auto name = TensorName(role, layer);
    const gufo::safetensors::Tensor* found = nullptr;
    for (const auto& tensor : shard.header.tensors)
      if (tensor.name == name)
        found = &tensor;
    if (!found) {
      if (role == Role::kLmHead && allow_tied_head) {
        plan.head_tied = true;
        continue;
      }
      Bad("missing tensor " + name);
    }
    if (found->dtype != gufo::safetensors::Dtype::kBF16)
      Bad(name + " is not BF16");
    UploadItem item{name,
                    role,
                    layer,
                    found->shape,
                    0,
                    FileOffset(shard, *found),
                    found->end - found->begin};
    if (item.shape != TextShape(plan.text, role))
      Bad(name + " has shape " + ShapeText(item.shape));
    if (item.bytes != Elements(item.shape) * 2U)
      Bad(name + " is not BF16-sized");
    plan.weight_bytes += item.bytes;
    plan.items.push_back(std::move(item));
  }
  return plan;
}

std::uint64_t MemoryPlan::total() const {
  return weights + kv_cache + rope_tables + activations + scores +
         repeated_values + blas_workspace + logits + kept_rows;
}

MemoryPlan PlanDeviceMemory(const TextConfig& t, std::uint64_t weight_bytes,
                            std::size_t context, std::size_t chunk_rows,
                            bool keep_all_rows) {
  if (!context || context > kMaxContext)
    Bad("context must be 1.." + std::to_string(kMaxContext));
  if (!chunk_rows)
    Bad("zero chunk rows");
  const std::uint64_t h = t.hidden, q = std::uint64_t(t.heads) * t.head_dim,
                      kv = std::uint64_t(t.kv_heads) * t.head_dim, f = t.mlp;
  MemoryPlan m;
  m.context = context;
  m.chunk_rows = chunk_rows;
  m.weights = weight_bytes;
  m.kv_cache = kv::CacheBytes(t.layers, kv, context);
  m.rope_tables = std::uint64_t(context) * (t.head_dim / 2) * 2U * 2U;
  // Residual, norm output, branch (BF16); q, gate, attention (BF16); k, v
  // (BF16); MLP gate and up (BF16); ids (uint32); tap staging (FP32).
  const std::uint64_t per_row =
      3U * h * 2U + 3U * q * 2U + 2U * kv * 2U + 2U * f * 2U + 4U + h * 4U;
  m.activations = per_row * chunk_rows;
  m.scores = std::uint64_t(chunk_rows) * t.heads * context * 2U;
  m.repeated_values = std::uint64_t(context) * t.heads * t.head_dim * 2U;
  m.blas_workspace = kBlasWorkspaceBytes;
  // Head batch: input rows and normed rows (BF16), logits BF16 and FP32.
  m.logits = std::uint64_t(kHeadBatchRows) * (2U * h * 2U + t.vocab * 6U);
  m.kept_rows = (keep_all_rows ? std::uint64_t(context) : 1U) * h * 2U;
  return m;
}

std::string DescribeMemory(const MemoryPlan& m) {
  std::string text;
  const auto line = [&](const char* name, std::uint64_t bytes) {
    char buffer[160];
    std::snprintf(buffer, sizeof buffer, "  %-16s %15llu bytes %8.3f GB\n",
                  name, static_cast<unsigned long long>(bytes),
                  double(bytes) / 1e9);
    text += buffer;
  };
  text += "Muse-Glimmer device memory claim (context " +
          std::to_string(m.context) + ", prefill chunk " +
          std::to_string(m.chunk_rows) + " rows):\n";
  line("weights", m.weights);
  line("kv cache", m.kv_cache);
  line("rope tables", m.rope_tables);
  line("activations", m.activations);
  line("scores", m.scores);
  line("repeated values", m.repeated_values);
  line("blas workspace", m.blas_workspace);
  line("logits", m.logits);
  line("kept rows", m.kept_rows);
  line("total", m.total());
  return text;
}

}  // namespace muse_glimmer
