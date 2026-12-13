// SPDX-License-Identifier: MIT
// TEST-ONLY. Scalar FP32 reference of the Muse-Glimmer text decoder: the CPU
// oracle of this extension. It is linked into test targets and never into a
// manifest provider (no CPU is ever shipped).
//
// Structure and style credit: mecattaf/gemmascope-gufo-extension c4443ed
// src/reference.{hpp,cpp} (MIT, same author), itself transferred from
// franzmoca/gemma4-gufo-extension a71716a reference.cpp (MIT, Francesco Moca):
// double-accumulating matmul, per-head rotation, windowed attention over the
// whole K/V cache, layer loop. Changed here: the Muse-Glimmer graph as
// transformers 5.17.0 modeling_muse_glimmer.py defines it (docs/
// MODEL-CONTRACTS.md lists each semantic with its source line), the
// muse_glimmer::Engine interface, taps, overrides, a read-out, and
// fault-injection switches for the negative controls of the test.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "engine.hpp"

namespace muse_glimmer {

// Text decoder dimensions read from <dir>/config.json (text_config). The real
// config goes through ParseConfig (config.hpp); the tiny fixture does not pass
// that validator, so the reference reads the fields itself and checks only
// that they are present and self-consistent.
struct ReferenceConfig {
  std::size_t layers = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0;
  std::size_t mlp = 0, vocab = 0, window = 0, max_positions = 0;
  double rms_eps = 0, post_norm_eps = 0, qk_scale_factor = 0;
  double output_multiplier = 0, softcap = 0, rope_theta = 0;
  std::vector<LayerKind> kinds;
  std::vector<double> layer_rope_theta;  // 0: the layer has no position info
};

ReferenceConfig ReadReferenceConfig(const std::filesystem::path& model_dir);

// Single switches that each break one term of the graph. Default: faithful.
// Used only by tests, as negative controls.
struct ReferenceFaults {
  double post_norm_eps = -1.0;   // >= 0: use this eps for the two post norms
  bool drop_qk_scale = false;    // do not multiply q by qk_scale_factor
  bool drop_gate = false;        // skip the sigmoid attention gate
  bool rope_on_nope = false;     // also rotate on layers with theta 0
  int window_delta = 0;          // sliding window = window + delta
  bool drop_softcap = false;     // logits = logits * multiplier only
  bool drop_embed_norm = false;  // no weightless norm after the embedding
};

// Visibility rule of attention: may query position `q` read key position `k`?
// Causal (k <= q) and, on a sliding layer, k > q - window (transformers
// sliding_window_overlay): exactly `window` keys, the query itself included.
bool AttendsTo(LayerKind kind, std::size_t window, std::size_t q,
               std::size_t k);

// A tensor read from a small safetensors file (BF16/F32/I64/U8 only).
struct LoadedTensor {
  std::vector<std::uint64_t> shape;
  std::vector<float> f32;         // F32 or BF16 payloads, widened
  std::vector<std::int64_t> i64;  // I64 payloads
  std::vector<std::uint8_t> u8;   // U8 payloads
};
std::map<std::string, LoadedTensor> ReadSmallSafetensors(
    const std::filesystem::path& file);

class ReferenceEngine final : public Engine {
public:
  // Loads <model_dir>/config.json and model.safetensors (one file, BF16 or
  // F32). Refuses models above 50 million text parameters: this is a test
  // oracle for fixtures, not an engine for the real 30B model.
  static std::unique_ptr<ReferenceEngine> Load(
      const std::filesystem::path& model_dir,
      const ReferenceFaults& faults = {});

  ~ReferenceEngine() override;

  const ReferenceConfig& config() const;

  // The FP32 input row of one token: embedding then (unless faulted) the
  // weightless RMS norm. An override row replaces exactly this.
  std::vector<float> EmbeddingRow(std::int32_t id) const;

  void Reset() override;
  void Append(std::span<const std::int32_t> ids, const AppendOptions& options,
              TapOutput* taps) override;
  void Truncate(std::size_t n) override;
  std::vector<float> LastLogits() override;
  std::vector<float> AllLogits() override;
  std::vector<std::vector<TopEntry>> HeadReadout(std::span<const float> rows,
                                                 std::size_t count,
                                                 std::size_t k) override;
  std::size_t ContextLimit() const override;
  std::size_t Length() const override;

private:
  struct Impl;
  explicit ReferenceEngine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace muse_glimmer
