// Binding and validation of the DFlash drafter file (dflash-kquant.gguf).
// Own work (MIT). The metadata and tensor names are those of llama.cpp b11719's
// "dflash" architecture (src/models/dflash.cpp:7-119 and :121-334, MIT); the
// values checked by default are those read from the released file
// (docs/MODEL-CONTRACTS.md, "DFlash drafter file").
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace muse_glimmer {

struct DflashConfig {
  std::uint32_t blocks = 5;         // dflash.block_count
  std::uint32_t hidden = 6656;      // dflash.embedding_length
  std::uint32_t ffn = 19968;        // dflash.feed_forward_length
  std::uint32_t heads = 32;         // dflash.attention.head_count
  std::uint32_t kv_heads = 8;       // dflash.attention.head_count_kv
  std::uint32_t head_dim = 128;     // key_length == value_length
  float rope_base = 500000.0F;      // dflash.rope.freq_base
  float rms_eps = 1e-5F;            // dflash.attention.layer_norm_rms_epsilon
  std::uint32_t block_size = 16;    // dflash.block_size
  std::uint32_t sliding_window = 2048;
  std::uint32_t mask_token_id = 201818;  // tokenizer.ggml.mask_token_id
  // dflash.target_layers: layer-INPUT indices of the target (the converter adds
  // one to the transformers ids), that is the outputs of layers index - 1.
  std::vector<std::uint32_t> target_layers{2, 14, 26, 38, 50};
  std::size_t tensor_count = 58;

  std::size_t q_width() const { return std::size_t{heads} * head_dim; }
  std::size_t kv_width() const { return std::size_t{kv_heads} * head_dim; }
  // Width of one context feature row: every target layer's hidden row.
  std::size_t feature_width() const { return target_layers.size() * hidden; }
  // The engine's tap layers (tap l = output of decoder layer l): index - 1.
  std::vector<std::uint32_t> TapLayers() const;
};

// One bound tensor. `in` is GGUF ne[0] (the contraction width of a matrix),
// `out` is ne[1] (1 for a vector). `data` points into the mapped file.
struct DflashTensor {
  gufo::core::GgmlType type = gufo::core::GgmlType::kF32;
  std::uint64_t in = 0;
  std::uint64_t out = 1;
  const void* data = nullptr;
  std::size_t bytes = 0;
};

struct DflashBlock {
  DflashTensor attn_norm, attn_q, attn_k, attn_v, attn_output;
  DflashTensor attn_q_norm, attn_k_norm;
  DflashTensor ffn_norm, ffn_gate, ffn_up, ffn_down;
};

class DflashFiles {
public:
  // Opens `file` and checks it against the released drafter's values.
  static std::unique_ptr<DflashFiles> Open(const std::filesystem::path& file,
                                           std::string* error);
  // Opens `file` and checks it against `expected` (the tiny test fixture uses
  // its own values). Everything that changes the graph is refused whatever the
  // expectation: a causal flag, a convolution or selector, a scale, a soft cap.
  static std::unique_ptr<DflashFiles> OpenWithExpectation(
      const std::filesystem::path& file, const DflashConfig& expected,
      std::string* error);
  // Same checks on an already open reader (it must outlive the result unless
  // the result owns it: pass ownership with the unique_ptr overload).
  static std::unique_ptr<DflashFiles> Bind(
      std::unique_ptr<gufo::core::GgufReader> reader,
      const DflashConfig& expected, std::string* error);

  const DflashConfig& config() const { return config_; }
  const DflashTensor& fc() const { return fc_; }
  const DflashTensor& enc_output_norm() const { return enc_output_norm_; }
  const DflashTensor& output_norm() const { return output_norm_; }
  const std::vector<DflashBlock>& blocks() const { return blocks_; }
  // Bytes of every bound tensor: what a device upload would claim.
  std::size_t tensor_bytes() const { return tensor_bytes_; }
  // The reader's file mappings, for gufo::hip::WeightUpload::CopyMapped
  // (the device drafter uploads every tensor as stored through them). Added by
  // package Q7.
  std::span<const gufo::core::GgufMappedRegion> mapped_regions() const {
    return reader_->GetMappedRegions();
  }

private:
  DflashFiles() = default;
  std::unique_ptr<gufo::core::GgufReader> reader_;
  DflashConfig config_;
  DflashTensor fc_, enc_output_norm_, output_norm_;
  std::vector<DflashBlock> blocks_;
  std::size_t tensor_bytes_ = 0;
};

}  // namespace muse_glimmer
