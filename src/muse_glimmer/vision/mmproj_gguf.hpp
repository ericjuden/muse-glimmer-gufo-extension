// Muse-Glimmer vision weights from the 1.0 and 1.5 projector GGUFs: header
// validation, the tensor map onto the tower's roles and a bounded GGUF to
// BF16 weight source for the existing device tower (VisionWeightSource).
// Own work (MIT); the format follows the GGUF specification (ggml-org/ggml
// docs/gguf.md, v3), the K-quant block layouts follow llama.cpp b11719 /
// Gufo v0.41.0 (kquant_dequant.hpp). HIP-free.
//
// What the file holds (read from the real file with a header parser, see
// docs/MODEL-CONTRACTS.md "Quantized image input"): architecture `clip`,
// `clip.projector_type = muse-glimmer`, 50 blocks, hidden 1536, FFN 8960, 16
// heads, patch 14, image size 896, spatial merge 2, projection 6656, eps 1e-5,
// 809 tensors: Q4_K (attn_q, attn_k, attn_out, ffn_up), Q6_K (attn_v,
// ffn_down), F32 (biases, norms, patch and position tables), BF16 (mm.0,
// mm.1, mm.2).
//
// Meta's 1.5 projector uses clip.vision.projector_type = muse-glimmer-1.5,
// Q4_1 and Q8_0 in place of Q4_K and Q6_K. Both temporal slabs are present
// (v.patch_embd.weight and v.patch_embd.weight.1), giving 810 tensors.
// The Unsloth Q8_0 projector uses Q8_0 for all 303 linear matrices,
// including mm.0, mm.1 and mm.2, with the same geometry and role map.
// The learned position table uses row-major ij coordinates, already the
// layout used by MakeVisionPlan. Width still comes first for axial RoPE.
//
// Mapping (GGUF `ne` is innermost-first, so a matrix `ne = {in, out}` is the
// tower's row-major [out][in]):
//   v.blk.N.attn_q/k/v/out.{weight,bias}   -> layers.N.attn.{q,k,v}_proj / proj
//       q and k (weights and biases) are stored in llama.cpp's interleaved
//       RoPE order: within each 96-wide head, file index 2j holds the
//       checkpoint's index j and 2j+1 holds j+48. The loader restores the
//       checkpoint order (measured on the real file, bias by value).
//   v.blk.N.ffn_up / ffn_down .{weight,bias} -> layers.N.mlp.fc1 / fc2
//   v.blk.N.ln1 / ln2 .{weight,bias}       -> layers.N.norm1 / norm2
//   v.pre_ln / v.post_ln                   -> ln_pre / ln_post
//   v.position_embd.weight (1536, 1024)    -> position table [1024][1536]
//   v.patch_embd.weight (14, 14, 3, 1536)  -> patch embedding [1536][1176]:
//       the GGUF holds ONE temporal slice, the sum of the checkpoint's two
//       (measured on the real files: it equals the sum over t exactly). An
//       image is fed to the tower as two equal temporal frames, so the sum is
//       equivalent; the tower's two slices are each given half of it (exact
//       in BF16), which keeps the tensor's shape and its rank-1 behaviour.
//   mm.0 / mm.1 / mm.2 .weight             -> adapter fc1, fc2, vision
//   projection
// Everything is delivered to the tower as BF16 (F32 rounded to nearest even;
// the checkpoint's BF16 values survive F32 exactly).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <variant>
#include <vector>

#include "geometry.hpp"
#include "image.hpp"
#include "weights.hpp"

namespace muse_glimmer::vision {

enum class GgufTensorType : std::uint32_t {
  kF32 = 0,
  kQ4_1 = 3,
  kQ8_0 = 8,
  kQ4K = 12,
  kQ6K = 14,
  kBF16 = 30,
};

struct MmprojTensorInfo {
  std::string name;
  std::vector<std::uint64_t> ne;  // innermost first
  GgufTensorType type = GgufTensorType::kF32;
  std::uint64_t offset = 0;  // absolute file offset of the first byte
  std::uint64_t bytes = 0;
  std::uint64_t elements() const;
};

// What the header must say. The defaults are the real file; tests pass a
// smaller synthetic one.
struct MmprojExpectation {
  std::size_t layers = 50;
  std::size_t hidden = 1536;
  std::size_t mlp = 8960;
  std::size_t heads = 16;
  std::size_t patch = 14;
  std::size_t image_size = 896;
  std::size_t merge = 2;
  std::size_t projection = 6656;  // text hidden size
  std::size_t adapter = 4096;     // width of mm.1
  std::size_t temporal_patch = 2;
  std::size_t pos_side = 32;  // position table is pos_side^2 rows
  double eps = 1e-5;
  // Tensor count of the file; 0 derives it (16 per block + 9 or 10).
  std::uint64_t tensor_count = 0;
  std::string projector_type;  // empty accepts either supported version
};

// The tower's per-layer attention kind is not in the file; the official
// pattern is full attention in every 4th layer (3, 7, ...) and in the last.
std::vector<bool> OfficialFullLayers(std::size_t layers);

class MmprojFile {
public:
  // Reads and validates the header only (no tensor data). Throws
  // std::runtime_error with a message naming the first problem.
  static std::shared_ptr<const MmprojFile> Open(
      const std::filesystem::path& file, const MmprojExpectation& expect = {});

  const std::filesystem::path& path() const { return path_; }
  const VisionGeometry& geometry() const { return geometry_; }
  const MmprojExpectation& expectation() const { return expect_; }
  std::size_t tensor_count() const { return tensors_.size(); }
  const std::map<std::string, MmprojTensorInfo, std::less<>>& tensors() const {
    return tensors_;
  }
  // Throws std::out_of_range when the file has no such tensor.
  const MmprojTensorInfo& Find(const std::string& name) const;
  // The GGUF tensor that fills a tower role.
  static std::string TensorName(VisionTensor tensor, std::size_t layer);
  const MmprojTensorInfo& Find(VisionTensor tensor, std::size_t layer) const {
    return Find(TensorName(tensor, layer));
  }
  // The image processor settings the file implies (patch, merge, mean, std;
  // the rest are the official processor's, see MODEL-CONTRACTS).
  ImageProcessorConfig ProcessorConfig() const;

private:
  MmprojFile() = default;
  std::filesystem::path path_;
  MmprojExpectation expect_;
  VisionGeometry geometry_;
  std::map<std::string, MmprojTensorInfo, std::less<>> tensors_;
};

// Chunk size of the dequantized stream (BF16 bytes) and of the packed reads:
// the working set of a source is below 2 * kReadChunkBytes plus one row (one
// head of rows for q and k).
class MmprojWeightSource final : public VisionWeightSource {
public:
  // `chunk_bytes` bounds both the packed read and the BF16 output of one chunk
  // (at least one row is always taken); tests lower it to exercise chunking.
  explicit MmprojWeightSource(std::shared_ptr<const MmprojFile> file,
                              std::size_t chunk_bytes = kReadChunkBytes);
  std::uint64_t Bytes(VisionTensor tensor, std::size_t layer) const override;
  void Stream(VisionTensor tensor, std::size_t layer,
              const ChunkSink& sink) const override;
  // Largest host working set (read, output and row buffers) used so far.
  std::size_t PeakWorkingBytes() const;

private:
  std::shared_ptr<const MmprojFile> file_;
  std::size_t chunk_bytes_;
  mutable std::mutex mutex_;
  mutable std::vector<std::byte> packed_;
  mutable std::vector<std::byte> out_;
  mutable std::vector<float> row_;
  mutable std::size_t peak_ = 0;
};

}  // namespace muse_glimmer::vision
