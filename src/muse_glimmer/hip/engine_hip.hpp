// The Muse-Glimmer text engine on a HIP device (gfx1151). Own work (MIT).
// HIP-free header: the runner, the probe and the tests include it from plain
// C++; the implementation is engine_hip.hip.
//
// Numerics follow the transformers 5.17.0 bf16 graph (numerics.hpp,
// native_ops.hpp): BF16 weights unchanged; BF16 activations at the graph's
// rounding points (each Linear, norm output, residual add, gate product,
// softmax cast), FP32 inside norms, softmax and GEMM accumulation; the head
// and the four softcap steps rounded to BF16.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/hip/upload_plan.hpp"
#include "muse_glimmer/model_files.hpp"

namespace muse_glimmer {

struct HipEngineOptions {
  // Positions the K/V cache holds: 1..kMaxContext, default kDefaultContext.
  std::size_t context = kDefaultContext;
  // Rows per prefill chunk; 0 = kv::PrefillChunkRows (scores within 256 MiB
  // at a full context, at most 512).
  std::size_t chunk_rows = 0;
  // Keep every row of the last Append for AllLogits (tests and the probe);
  // otherwise only the last row is kept and AllLogits throws.
  bool keep_all_rows = false;
  // Load messages (the memory claim, timings). May be empty.
  std::function<void(std::string_view)> log;
};

struct HipLoadReport {
  MemoryPlan claim;  // printed before any allocation
  std::uint64_t resident_weight_bytes = 0;
  double load_seconds = 0.0;           // weight upload
  std::size_t device_free_before = 0;  // hipMemGetInfo before allocation
  std::size_t device_free_after = 0;   // after weights, caches and scratch
  std::size_t device_total = 0;
};

class HipEngine final : public Engine {
public:
  // The official checkpoint (ModelFiles validated it).
  static std::unique_ptr<HipEngine> Open(const ModelFiles& files,
                                         const HipEngineOptions& options);
  // Any plan of the same graph (the tiny test model).
  static std::unique_ptr<HipEngine> Open(const UploadPlan& plan,
                                         const HipEngineOptions& options);
  ~HipEngine() override;
  HipEngine(const HipEngine&) = delete;
  HipEngine& operator=(const HipEngine&) = delete;

  void Reset() override;
  void Append(std::span<const std::int32_t> ids, const AppendOptions& options,
              TapOutput* taps) override;
  // After Truncate(n) with n < Length(), LastLogits and AllLogits throw
  // std::logic_error until the next Append (the dropped rows' hidden states
  // are gone).
  void Truncate(std::size_t n) override;
  std::vector<float> LastLogits() override;
  std::vector<float> AllLogits() override;
  // FP32 rows are rounded to BF16 (the residual stream's type), then final
  // norm, head, multiplier and softcap as for the model's own logits, then an
  // FP32 softmax over the vocabulary; top k by probability, lowest id first
  // on ties. A tap of layer 51 therefore reproduces the model's own
  // distribution exactly.
  std::vector<std::vector<TopEntry>> HeadReadout(std::span<const float> rows,
                                                 std::size_t count,
                                                 std::size_t k) override;
  // As HeadReadout up to the head's BF16 output, then multiplier and softcap
  // in FP32 (engine.hpp).
  std::vector<std::vector<TopEntry>> LensHeadReadout(
      std::span<const float> rows, std::size_t count, std::size_t k) override;
  std::size_t ContextLimit() const override;
  std::size_t Length() const override;

  const TextConfig& text() const;
  std::size_t chunk_rows() const;
  const HipLoadReport& load_report() const;
  // Blocks until the device finished all queued work (timing).
  void Synchronize();

private:
  struct Impl;
  explicit HipEngine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace muse_glimmer
