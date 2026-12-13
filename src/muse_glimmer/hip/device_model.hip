// Own work (MIT); see device_model.hpp for the donor credits.
#include <chrono>
#include <cstdio>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

#include "muse_glimmer/hip/device_model.hpp"

namespace muse_glimmer {
namespace {

// Shard descriptors for WeightUpload: opened read-only, never mapped. The
// uploader duplicates them; these are closed when the load returns.
class OpenShards {
public:
  explicit OpenShards(const UploadPlan& plan) {
    for (std::size_t i = 0; i < plan.shards.size(); ++i) {
      std::string error;
      const auto file = gufo::platform::OpenReadFile(plan.shards[i], &error);
      if (!gufo::platform::FileValid(file))
        throw std::runtime_error("Muse-Glimmer: cannot open " +
                                 plan.shards[i].filename().string() + ": " +
                                 error);
      files_.push_back(file);
      const auto size = gufo::platform::FileSizeBytes(file);
      if (!size || *size != plan.shard_sizes[i])
        throw std::runtime_error(
            "Muse-Glimmer: " + plan.shards[i].filename().string() +
            " changed size since discovery");
      regions_.push_back({.data = nullptr,
                          .size = static_cast<std::size_t>(*size),
                          .file_descriptor = file,
                          .source_path = plan.shards[i]});
    }
  }
  ~OpenShards() {
    for (const auto file : files_)
      gufo::platform::CloseFile(file);
  }
  OpenShards(const OpenShards&) = delete;
  OpenShards& operator=(const OpenShards&) = delete;
  std::span<const gufo::core::GgufMappedRegion> regions() const {
    return regions_;
  }

private:
  std::vector<gufo::platform::PlatformFile> files_;
  std::vector<gufo::core::GgufMappedRegion> regions_;
};

void Drain(gufo::hip::WeightUpload* upload) noexcept {
  if (!upload)
    return;
  try {
    std::string ignored;
    (void)upload->Finish(&ignored);
  } catch (...) {
    std::fputs("Muse-Glimmer: weight upload drain failed\n", stderr);
  }
}

}  // namespace

std::uint64_t DeviceLayer::Bytes() const noexcept {
  return input_norm.size() + q.size() + k.size() + v.size() + gate.size() +
         o.size() + post_attention_norm.size() + pre_feedforward_norm.size() +
         mlp_gate.size() + mlp_up.size() + mlp_down.size() +
         post_feedforward_norm.size();
}

native::DeviceBuffer& DeviceModel::Destination(const UploadItem& item) {
  switch (item.role) {
    case Role::kEmbedTokens:
      return embedding_;
    case Role::kFinalNorm:
      return final_norm_;
    case Role::kLmHead:
      return head_;
    default:
      break;
  }
  auto& l = layers_.at(static_cast<std::size_t>(item.layer));
  switch (item.role) {
    case Role::kInputNorm:
      return l.input_norm;
    case Role::kQProj:
      return l.q;
    case Role::kKProj:
      return l.k;
    case Role::kVProj:
      return l.v;
    case Role::kAttnGate:
      return l.gate;
    case Role::kOProj:
      return l.o;
    case Role::kPostAttnNorm:
      return l.post_attention_norm;
    case Role::kPreFfNorm:
      return l.pre_feedforward_norm;
    case Role::kGateProj:
      return l.mlp_gate;
    case Role::kUpProj:
      return l.mlp_up;
    case Role::kDownProj:
      return l.mlp_down;
    case Role::kPostFfNorm:
      return l.post_feedforward_norm;
    default:
      break;
  }
  throw std::invalid_argument("Muse-Glimmer: not a text tensor: " + item.name);
}

DeviceModel::DeviceModel(const UploadPlan& plan, const Log& log)
    : text_(plan.text), head_tied_(plan.head_tied) {
  const auto expected =
      2U + plan.text.layers * kTensorsPerLayer + (plan.head_tied ? 0U : 1U);
  if (plan.items.size() != expected)
    throw std::invalid_argument(
        "Muse-Glimmer: upload plan has " + std::to_string(plan.items.size()) +
        " tensors, expected " + std::to_string(expected));
  layers_.resize(plan.text.layers);
  // Allocate everything first: an out-of-memory stops before any read.
  for (const auto& item : plan.items) {
    auto& buffer = Destination(item);
    if (buffer.size())
      throw std::invalid_argument("Muse-Glimmer: duplicate tensor " +
                                  item.name);
    buffer.Resize(item.bytes);
  }
  if (log)
    log("Muse-Glimmer: allocated " + std::to_string(ResidentBytes()) +
        " device bytes for " + std::to_string(plan.items.size()) +
        " text tensors; uploading");
  const auto begin = std::chrono::steady_clock::now();
  OpenShards shards(plan);
  std::string error;
  auto upload = gufo::hip::WeightUpload::Create(shards.regions(), &error);
  if (!upload)
    throw std::runtime_error("Muse-Glimmer weight upload: " + error);
  try {
    for (const auto& item : plan.items) {
      auto& buffer = Destination(item);
      if (!upload->Copy(static_cast<std::uint32_t>(item.shard), item.offset,
                        static_cast<std::size_t>(item.bytes), buffer.data(),
                        &error))
        throw std::runtime_error("Muse-Glimmer weight upload of " + item.name +
                                 ": " + error);
    }
    if (!upload->Finish(&error))
      throw std::runtime_error("Muse-Glimmer weight upload: " + error);
  } catch (...) {
    // Queued copies still write into this object's buffers.
    Drain(upload.get());
    throw;
  }
  upload_seconds_ =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
          .count();
}

std::uint64_t DeviceModel::ResidentBytes() const noexcept {
  std::uint64_t total = embedding_.size() + final_norm_.size() + head_.size();
  for (const auto& layer : layers_)
    total += layer.Bytes();
  return total;
}

}  // namespace muse_glimmer
