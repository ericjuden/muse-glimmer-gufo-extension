// The main Muse-Glimmer GGUF: tensor table and validation. Own work (MIT).
// HIP-free; CPU-tested by muse_glimmer.gguf_files.
//
// The file is opened through Gufo's public reader (<gufo/ext/gguf_reader.hpp>),
// which maps it to parse the header. Everything the engine needs (the
// configuration, the chat template and, per tensor, its type, shape, absolute
// file offset and byte size) is copied out and the reader is closed before
// OpenGgufFiles returns: no mapping is kept. The device model then reads the
// tensor bytes with bounded preads (gufo::hip::WeightUpload).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "muse_glimmer/gguf/gguf_config.hpp"

namespace muse_glimmer {

enum class GgufRole : std::uint8_t {
  kTokenEmbd,
  kOutputNorm,
  kOutput,
  // Per layer, in kGgufLayerRoles order.
  kAttnNorm,
  kAttnQ,
  kAttnK,
  kAttnV,
  kAttnGate,
  kAttnOutput,
  kAttnQNorm,
  kAttnKNorm,
  kPostAttnNorm,
  kFfnNorm,
  kFfnGate,
  kFfnUp,
  kFfnDown,
  kPostFfwNorm,
};

inline constexpr GgufRole kGgufLayerRoles[] = {
    GgufRole::kAttnNorm,     GgufRole::kAttnQ,     GgufRole::kAttnK,
    GgufRole::kAttnV,        GgufRole::kAttnGate,  GgufRole::kAttnOutput,
    GgufRole::kAttnQNorm,    GgufRole::kAttnKNorm, GgufRole::kPostAttnNorm,
    GgufRole::kFfnNorm,      GgufRole::kFfnGate,   GgufRole::kFfnUp,
    GgufRole::kFfnDown,      GgufRole::kPostFfwNorm};
inline constexpr std::size_t kGgufTensorsPerLayer =
    sizeof(kGgufLayerRoles) / sizeof(kGgufLayerRoles[0]);

// The GGUF tensor name of a role ("blk.<l>.attn_q.weight", "output.weight").
std::string GgufTensorName(GgufRole role, int layer = -1);
// True for the F32 vectors (norm weights).
bool IsVectorRole(GgufRole role);
// Expected GGUF dimensions (ggml order: dims[0] is the row width, the input
// side of a matrix; dims[1] the row count, its output side).
std::vector<std::uint64_t> GgufShape(const GgufTextConfig& config,
                                     GgufRole role);

struct GgufTensor {
  std::string name;
  GgufRole role{};
  int layer = -1;
  std::vector<std::uint64_t> dims;
  QuantType type = QuantType::kF32;
  std::uint64_t offset = 0;  // absolute byte offset in the file
  std::uint64_t bytes = 0;

  std::uint64_t cols() const { return dims.at(0); }
  std::uint64_t rows() const { return dims.size() > 1 ? dims[1] : 1; }
  std::uint64_t row_bytes() const { return RowBytes(type, cols()); }
};

struct GgufFiles {
  std::filesystem::path model;  // the main .gguf
  std::uint64_t file_size = 0;
  GgufTextConfig config;
  // token_embd, layers 0..L-1 in kGgufLayerRoles order, output_norm, output.
  std::vector<GgufTensor> tensors;
  std::string chat_template;  // tokenizer.chat_template ("" when absent)
  std::uint32_t file_type = 0;  // general.file_type (llama.cpp ftype)
  std::uint64_t weight_bytes = 0;

  const GgufTensor& Find(GgufRole role, int layer = -1) const;
  // "Q4_K 410, Q5_K 8, F32 313" in ascending type code order.
  std::string TypeSummary() const;
};

struct GgufOpenOptions {
  // Require the Muse-Glimmer-30B dimensions (RequireOfficialConfig). Test
  // models (the tiny fixture) set this to false.
  bool require_official = true;
};

// Opens, validates and closes the main GGUF. Validation: every metadata key
// (ParseGgufConfig); exactly 3 + 14 x layers tensors, each with the expected
// name, dimensions and an accepted storage type (matrices Q4_K, Q5_K, Q6_K or
// Q8_0; norm weights F32), byte size equal to its encoded size and its bytes
// inside the file. Throws std::invalid_argument (contract) or
// std::runtime_error (I/O) naming the file and the offending key or tensor.
GgufFiles OpenGgufFiles(const std::filesystem::path& model,
                        const GgufOpenOptions& options = {});

// The same from a GGUF image in memory (tests). `label` names it in errors;
// offsets are relative to the image.
GgufFiles ParseGgufImage(std::span<const std::byte> image,
                         const std::filesystem::path& label,
                         const GgufOpenOptions& options = {});

// The main GGUF in `directory`: the one *.gguf whose general.architecture is
// muse-glimmer. nullopt when there is none; throws std::invalid_argument when
// there are several.
std::optional<std::filesystem::path> FindMainGguf(
    const std::filesystem::path& directory);

}  // namespace muse_glimmer
