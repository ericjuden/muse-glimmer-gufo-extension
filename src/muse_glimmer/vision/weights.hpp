// Muse-Glimmer vision weights: where each vision tensor lives on disk and a
// bounded reader for it. Own work (MIT). HIP-free. The tower is read from
// shard 1 and the adapter and projection from shard 2 of the official
// checkpoint by `pread` in chunks of at most kReadChunkBytes, never by mapping
// a whole shard; the tiny test fixture is a single safetensors file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <gufo/ext/safetensors.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../model_files.hpp"
#include "geometry.hpp"

namespace muse_glimmer::vision {

inline constexpr std::size_t kReadChunkBytes = std::size_t{16} << 20;

struct TensorRecord {
  std::filesystem::path file;
  std::uint64_t offset = 0;  // absolute file offset of the first byte
  std::uint64_t bytes = 0;
  gufo::safetensors::Dtype dtype = gufo::safetensors::Dtype::kBF16;
  std::vector<std::uint64_t> shape;
};

// A missing name throws std::out_of_range.
using TensorRecords = std::function<TensorRecord(std::string_view name)>;

// The vision tensors of an opened model directory (ModelFiles must outlive
// the returned function).
TensorRecords RecordsFromModel(const ModelFiles& files);
// Every tensor of one safetensors file, by name.
TensorRecords RecordsFromFile(const std::filesystem::path& file);

// Vision tensor names (the official checkpoint's; the tiny fixture uses the
// same). `layer` is ignored for tensors outside the layers.
enum class VisionTensor : std::uint8_t {
  kPatchEmbed,
  kPositionTable,
  kLnPreWeight,
  kLnPreBias,
  kLnPostWeight,
  kLnPostBias,
  kAdapterFc1,
  kAdapterFc2,
  kProjection,
  kNorm1Weight,
  kNorm1Bias,
  kNorm2Weight,
  kNorm2Bias,
  kQWeight,
  kQBias,
  kKWeight,
  kKBias,
  kVWeight,
  kVBias,
  kProjWeight,
  kProjBias,
  kFc1Weight,
  kFc1Bias,
  kFc2Weight,
  kFc2Bias,
};
inline constexpr std::size_t kFirstLayerTensor =
    static_cast<std::size_t>(VisionTensor::kNorm1Weight);
inline constexpr std::size_t kVisionTensorKinds =
    static_cast<std::size_t>(VisionTensor::kFc2Bias) + 1;

std::string VisionTensorName(VisionTensor tensor, std::size_t layer = 0);
std::vector<std::uint64_t> VisionTensorShape(const VisionGeometry& geometry,
                                             VisionTensor tensor);

// The record of `tensor`, checked: BF16, the geometry's shape, the exact byte
// count. Throws std::runtime_error naming the tensor otherwise.
TensorRecord RequireVisionTensor(const TensorRecords& records,
                                 const VisionGeometry& geometry,
                                 VisionTensor tensor, std::size_t layer = 0);

// Reads a record in chunks of at most kReadChunkBytes with pread; calls
// `sink(offset_in_tensor, bytes)` per chunk, in order.
void ReadRecordChunks(
    const TensorRecord& record,
    const std::function<void(std::uint64_t, std::span<const std::byte>)>& sink);

// The whole tensor as FP32 (BF16 or F32 on disk). For the tiny fixture and
// tests; the device path uploads BF16 chunks instead.
std::vector<float> ReadRecordAsFloat(const TensorRecord& record);

// Where the tower gets its weights from: the official safetensors checkpoint
// (released path) or the mmproj GGUF (mmproj_gguf.hpp). Either way the tower
// receives every tensor as BF16, row-major, in the shape VisionTensorShape
// gives, in chunks of at most kReadChunkBytes, so the device upload never
// holds more than one chunk on the host.
class VisionWeightSource {
public:
  using ChunkSink =
      std::function<void(std::uint64_t, std::span<const std::byte>)>;
  virtual ~VisionWeightSource() = default;
  // Size in bytes of the tensor as the tower stores it (BF16). Throws
  // std::runtime_error naming the tensor if it is missing or malformed.
  virtual std::uint64_t Bytes(VisionTensor tensor, std::size_t layer) const = 0;
  // Calls `sink(offset_in_tensor, bytes)` in order until Bytes() are
  // delivered. One Stream at a time per source.
  virtual void Stream(VisionTensor tensor, std::size_t layer,
                      const ChunkSink& sink) const = 0;
};

// The official-checkpoint source: RequireVisionTensor + ReadRecordChunks.
std::unique_ptr<VisionWeightSource> MakeSafetensorsSource(
    TensorRecords records, VisionGeometry geometry);

}  // namespace muse_glimmer::vision
