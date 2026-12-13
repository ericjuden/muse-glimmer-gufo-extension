// SPDX-License-Identifier: MIT
// TEST-ONLY. A minimal GGUF v3 reader for the FP32 CPU reference: metadata
// scalars and strings, tensor infos, tensor bytes, and CPU dequantization to
// FP32 (reference_dequant.hpp). It reads small files fully into memory and
// refuses files above 64 MiB. The shipped engine never uses it.
//
// Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "reference.hpp"

namespace muse_glimmer {

enum class GgmlType : std::uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ8_0 = 8,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
};

const char* GgmlTypeName(GgmlType type);

struct GgufTensorInfo {
  std::string name;
  GgmlType type = GgmlType::kF32;
  std::vector<std::uint64_t> ne;  // GGUF order: ne[0] is the row length
  std::uint64_t offset = 0;       // from the start of the data section
  std::uint64_t nbytes = 0;
  std::uint64_t elements() const;
};

struct GgufValue {
  bool is_string = false, is_array = false;
  double number = 0;       // every numeric scalar, widened
  std::string text;        // strings
  std::size_t count = 0;   // array length (elements are not kept)
  std::uint32_t type = 0;  // GGUF value type id
};

class GgufFile {
public:
  // Small files only (<= 64 MiB): read fully into memory.
  static GgufFile Open(const std::filesystem::path& file);
  // Any size: the file is mapped read-only (page cache, not process memory);
  // tensors are decoded on demand by Dequantize and DequantizeRows.
  static GgufFile OpenMapped(const std::filesystem::path& file);

  const std::map<std::string, GgufValue>& metadata() const { return meta_; }
  const GgufValue* Find(const std::string& key) const;
  // Throw std::invalid_argument when the key is missing or has another kind.
  double Number(const std::string& key) const;
  std::string Text(const std::string& key) const;

  const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
  const GgufTensorInfo* FindTensor(const std::string& name) const;
  std::span<const std::uint8_t> Bytes(const GgufTensorInfo& info) const;

  // FP32 values of the tensor in memory order (ne[0] fastest). `read_as`
  // makes the reader decode the stored bytes as another quantization type
  // (the negative control "Q5_K read as Q4_K"); it must fit in the tensor.
  std::vector<float> Dequantize(
      const GgufTensorInfo& info,
      std::optional<GgmlType> read_as = std::nullopt) const;

  // FP32 values of `count` rows of a 2-D tensor starting at row `first`
  // (a row is ne[0] elements).
  std::vector<float> DequantizeRows(const GgufTensorInfo& info,
                                    std::size_t first, std::size_t count) const;

private:
  void Parse();
  std::span<const std::uint8_t> view_;
  std::shared_ptr<const void> keep_;  // owns the bytes or the mapping
  std::size_t data_start_ = 0;
  std::map<std::string, GgufValue> meta_;
  std::vector<GgufTensorInfo> tensors_;
};

// The weight-source seam of ReferenceEngine for a muse-glimmer GGUF: the
// config as llama.cpp's loader derives it from the metadata, and the weights
// dequantized to FP32 (token_embd, output, norms, every block). `faults`
// reaches the loader only for q5k_as_q4k.
ReferenceConfig ReadGgufReferenceConfig(const GgufFile& file);
ReferenceWeights LoadGgufWeights(const GgufFile& file,
                                 const ReferenceConfig& config,
                                 const ReferenceFaults& faults = {});
// The weights of one decoder layer, dequantized (about 2.3 GB of FP32 for the
// real model): the layer-at-a-time exact run frees it after use.
LayerWeights LoadGgufLayer(const GgufFile& file, const ReferenceConfig& config,
                           std::size_t layer);
std::unique_ptr<ReferenceEngine> LoadGgufReference(
    const std::filesystem::path& file, const ReferenceFaults& faults = {});

}  // namespace muse_glimmer
