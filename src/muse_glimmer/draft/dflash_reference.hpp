// TEST-ONLY FP32 CPU implementation of the DFlash drafter, written from
// llama.cpp b11719's plain DFlash graph as recorded in docs/MODEL-CONTRACTS.md
// ("DFlash drafter graph"). Own work (MIT). It dequantizes every matrix to FP32
// when it is built, so it is meant for the tiny fixture; it is never a source
// of a provider target (extension.cmake lists it only in test targets).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "dflash_files.hpp"
#include "drafter.hpp"

namespace muse_glimmer {

// Switches that deliberately break the graph, for the negative controls of
// muse_glimmer.dflash_reference_tiny. Every one must change the result.
struct DflashReferenceOptions {
  bool ignore_window =
      false;                  // attend to the whole context (no sliding window)
  bool causal_block = false;  // causal mask inside the block (DFlash is not)
  bool skip_enc_norm = false;  // skip enc.output_norm after fc
};

class DflashReference final : public Drafter {
public:
  DflashReference(const DflashFiles& files, std::size_t context_limit,
                  DflashReferenceOptions options = {});

  void AppendContext(std::span<const float> tap_rows,
                     std::uint32_t first_position) override;
  void Truncate(std::uint32_t n) override;
  std::vector<TokenId> Propose(TokenId anchor, std::uint32_t position,
                               std::uint32_t n, DraftHost& host) override;
  std::size_t BlockSize() const override { return config_.block_size; }

  std::size_t ContextLength() const { return length_; }
  // The rows 1..n of the last Propose after output_norm, [n][hidden]: what the
  // target's head reads (the "hidden" of the tiny capture).
  const std::vector<float>& LastHidden() const { return last_hidden_; }

private:
  struct Layer {
    std::vector<float> wq, wk, wv, wo, gate, up, down;
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
    std::vector<float> ctx_k, ctx_v;  // [length][kv_width], K after norm + RoPE
  };

  DflashConfig config_;
  DflashReferenceOptions options_;
  std::size_t limit_;
  std::size_t length_ = 0;
  std::vector<float> fc_, enc_norm_, output_norm_;
  std::vector<Layer> layers_;
  std::vector<float> last_hidden_;
};

}  // namespace muse_glimmer
