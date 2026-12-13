// Muse-Glimmer vision weights. Own work (MIT).
#include "weights.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>

#include "../safetensors.hpp"

namespace muse_glimmer::vision {
namespace {

std::string Format(const char* pattern, std::size_t layer) {
  std::string out(pattern);
  const auto at = out.find("%d");
  if (at != std::string::npos)
    out.replace(at, 2, std::to_string(layer));
  return out;
}

const char* Pattern(VisionTensor t) {
  switch (t) {
    case VisionTensor::kPatchEmbed:
      return "model.vision_tower.patch_embedder.patch_embedding.weight";
    case VisionTensor::kPositionTable:
      return "model.vision_tower.patch_embedder.position_embedding_table."
             "weight";
    case VisionTensor::kLnPreWeight:
      return "model.vision_tower.ln_pre.weight";
    case VisionTensor::kLnPreBias:
      return "model.vision_tower.ln_pre.bias";
    case VisionTensor::kLnPostWeight:
      return "model.vision_tower.ln_post.weight";
    case VisionTensor::kLnPostBias:
      return "model.vision_tower.ln_post.bias";
    case VisionTensor::kAdapterFc1:
      return "model.vision_adapter.fc1.weight";
    case VisionTensor::kAdapterFc2:
      return "model.vision_adapter.fc2.weight";
    case VisionTensor::kProjection:
      return "model.vision_projection.weight";
    case VisionTensor::kNorm1Weight:
      return "model.vision_tower.layers.%d.norm1.weight";
    case VisionTensor::kNorm1Bias:
      return "model.vision_tower.layers.%d.norm1.bias";
    case VisionTensor::kNorm2Weight:
      return "model.vision_tower.layers.%d.norm2.weight";
    case VisionTensor::kNorm2Bias:
      return "model.vision_tower.layers.%d.norm2.bias";
    case VisionTensor::kQWeight:
      return "model.vision_tower.layers.%d.attn.q_proj.weight";
    case VisionTensor::kQBias:
      return "model.vision_tower.layers.%d.attn.q_proj.bias";
    case VisionTensor::kKWeight:
      return "model.vision_tower.layers.%d.attn.k_proj.weight";
    case VisionTensor::kKBias:
      return "model.vision_tower.layers.%d.attn.k_proj.bias";
    case VisionTensor::kVWeight:
      return "model.vision_tower.layers.%d.attn.v_proj.weight";
    case VisionTensor::kVBias:
      return "model.vision_tower.layers.%d.attn.v_proj.bias";
    case VisionTensor::kProjWeight:
      return "model.vision_tower.layers.%d.attn.proj.weight";
    case VisionTensor::kProjBias:
      return "model.vision_tower.layers.%d.attn.proj.bias";
    case VisionTensor::kFc1Weight:
      return "model.vision_tower.layers.%d.mlp.fc1.weight";
    case VisionTensor::kFc1Bias:
      return "model.vision_tower.layers.%d.mlp.fc1.bias";
    case VisionTensor::kFc2Weight:
      return "model.vision_tower.layers.%d.mlp.fc2.weight";
    case VisionTensor::kFc2Bias:
      return "model.vision_tower.layers.%d.mlp.fc2.bias";
  }
  throw std::logic_error("unknown vision tensor");
}

std::string ShapeText(const std::vector<std::uint64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

struct Fd {
  int fd = -1;
  ~Fd() {
    if (fd >= 0)
      ::close(fd);
  }
};

}  // namespace

std::string VisionTensorName(VisionTensor tensor, std::size_t layer) {
  return Format(Pattern(tensor), layer);
}

std::vector<std::uint64_t> VisionTensorShape(const VisionGeometry& g,
                                             VisionTensor t) {
  using V = VisionTensor;
  switch (t) {
    case V::kPatchEmbed:
      return {g.hidden, g.patch_dim()};
    case V::kPositionTable:
      return {g.pos_side * g.pos_side, g.hidden};
    case V::kAdapterFc1:
      return {g.projector, g.out_hidden};
    case V::kAdapterFc2:
      return {g.projector, g.projector};
    case V::kProjection:
      return {g.text_hidden, g.projector};
    case V::kQWeight:
    case V::kKWeight:
    case V::kVWeight:
    case V::kProjWeight:
      return {g.hidden, g.hidden};
    case V::kFc1Weight:
      return {g.mlp, g.hidden};
    case V::kFc1Bias:
      return {g.mlp};
    case V::kFc2Weight:
      return {g.hidden, g.mlp};
    default:
      return {g.hidden};
  }
}

TensorRecords RecordsFromModel(const ModelFiles& files) {
  return [&files](std::string_view name) {
    if (!files.Contains(name))
      throw std::out_of_range("Muse-Glimmer: no tensor " + std::string(name));
    const auto& location = files.Find(name);
    TensorRecord record;
    record.file = files.shard_paths().at(location.shard);
    record.offset = location.offset;
    record.bytes = location.bytes;
    record.dtype = gufo::safetensors::Dtype::kBF16;  // checked by ModelFiles
    record.shape = location.shape;
    return record;
  };
}

TensorRecords RecordsFromFile(const std::filesystem::path& file) {
  const auto shard = ReadShardHeader(file);
  auto table =
      std::make_shared<std::map<std::string, TensorRecord, std::less<>>>();
  for (const auto& tensor : shard.header.tensors) {
    TensorRecord record;
    record.file = file;
    record.offset = FileOffset(shard, tensor);
    record.bytes = tensor.end - tensor.begin;
    record.dtype = tensor.dtype;
    record.shape = tensor.shape;
    (*table)[tensor.name] = std::move(record);
  }
  return [table](std::string_view name) {
    const auto found = table->find(name);
    if (found == table->end())
      throw std::out_of_range("Muse-Glimmer: no tensor " + std::string(name));
    return found->second;
  };
}

TensorRecord RequireVisionTensor(const TensorRecords& records,
                                 const VisionGeometry& g, VisionTensor tensor,
                                 std::size_t layer) {
  const auto name = VisionTensorName(tensor, layer);
  auto record = records(name);
  const auto shape = VisionTensorShape(g, tensor);
  std::uint64_t elements = 1;
  for (const auto d : shape)
    elements *= d;
  if (record.dtype != gufo::safetensors::Dtype::kBF16 ||
      record.shape != shape || record.bytes != elements * 2)
    throw std::runtime_error(
        "Muse-Glimmer: tensor " + name + " is " +
        std::string(gufo::safetensors::Name(record.dtype)) + " " +
        ShapeText(record.shape) + " of " + std::to_string(record.bytes) +
        " bytes; expected BF16 " + ShapeText(shape));
  return record;
}

void ReadRecordChunks(
    const TensorRecord& record,
    const std::function<void(std::uint64_t, std::span<const std::byte>)>&
        sink) {
  Fd file;
  file.fd = ::open(record.file.c_str(), O_RDONLY | O_CLOEXEC);
  if (file.fd < 0)
    throw std::runtime_error("Muse-Glimmer: cannot open " +
                             record.file.string() + ": " +
                             std::strerror(errno));
  std::vector<std::byte> buffer(static_cast<std::size_t>(
      std::min<std::uint64_t>(record.bytes, kReadChunkBytes)));
  std::uint64_t done = 0;
  while (done < record.bytes) {
    const auto want = static_cast<std::size_t>(
        std::min<std::uint64_t>(record.bytes - done, kReadChunkBytes));
    std::size_t have = 0;
    while (have < want) {
      const auto got = ::pread(file.fd, buffer.data() + have, want - have,
                               static_cast<off_t>(record.offset + done + have));
      if (got < 0 && errno == EINTR)
        continue;
      if (got <= 0)
        throw std::runtime_error("Muse-Glimmer: short read of " +
                                 record.file.string());
      have += static_cast<std::size_t>(got);
    }
    sink(done, std::span<const std::byte>(buffer.data(), want));
    done += want;
  }
}

std::vector<float> ReadRecordAsFloat(const TensorRecord& record) {
  using D = gufo::safetensors::Dtype;
  if (record.dtype != D::kBF16 && record.dtype != D::kF32)
    throw std::runtime_error("Muse-Glimmer: tensor is neither BF16 nor F32");
  const std::size_t width = record.dtype == D::kBF16 ? 2 : 4;
  if (record.bytes % width != 0)
    throw std::runtime_error("Muse-Glimmer: tensor byte count");
  std::vector<float> out(static_cast<std::size_t>(record.bytes / width));
  ReadRecordChunks(
      record, [&](std::uint64_t offset, std::span<const std::byte> bytes) {
        const std::size_t first = static_cast<std::size_t>(offset / width);
        for (std::size_t i = 0; i < bytes.size() / width; ++i) {
          if (width == 2) {
            std::uint16_t half = 0;
            std::memcpy(&half, bytes.data() + i * 2, 2);
            const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
            std::memcpy(&out[first + i], &bits, 4);
          } else {
            std::memcpy(&out[first + i], bytes.data() + i * 4, 4);
          }
        }
      });
  return out;
}

namespace {

class SafetensorsSource final : public VisionWeightSource {
public:
  SafetensorsSource(TensorRecords records, VisionGeometry geometry)
      : records_(std::move(records)), geometry_(std::move(geometry)) {}
  std::uint64_t Bytes(VisionTensor tensor, std::size_t layer) const override {
    return RequireVisionTensor(records_, geometry_, tensor, layer).bytes;
  }
  void Stream(VisionTensor tensor, std::size_t layer,
              const ChunkSink& sink) const override {
    ReadRecordChunks(RequireVisionTensor(records_, geometry_, tensor, layer),
                     sink);
  }

private:
  TensorRecords records_;
  VisionGeometry geometry_;
};

}  // namespace

std::unique_ptr<VisionWeightSource> MakeSafetensorsSource(
    TensorRecords records, VisionGeometry geometry) {
  return std::make_unique<SafetensorsSource>(std::move(records),
                                             std::move(geometry));
}

}  // namespace muse_glimmer::vision
