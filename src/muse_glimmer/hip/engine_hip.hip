// The Muse-Glimmer HIP executor. Own work (MIT). The per-chunk call
// sequence (norm, projections, QK norm, RoPE, K/V append, eager attention,
// output projection, residual adds, SwiGLU MLP, final norm and head) is
// adapted from mecattaf/hy-memory-gufo-extension 8f420cae
// src/hymemory/text.hip TextDecoder::Forward and unlimited-svg-gufo-extension
// 8770ca92 src/unlimited_svg/text.hip (dense layer path; same author), with
// Muse-Glimmer's graph: the sigmoid attention gate on the same normed input,
// centered norms with eps 1e-5 (pre) and 1e-8 (post), weightless QK norms
// and the QK scale, RoPE only where layer_rope_theta is non-zero, sliding
// key ranges, the weightless embedding norm, and the softcapped head. The
// tap sink (requested layers only, FP32 rows to the host, a synchronisation
// only at those layers) follows the design of gemmascope-gufo-extension
// c4443ed src/hip/executor.hpp (TapCopy; same author); written here.
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "muse_glimmer/hip/device_model.hpp"
#include "muse_glimmer/hip/engine_hip.hpp"
#include "muse_glimmer/hip/hip_engine.hpp"
#include "muse_glimmer/hip/kv_layout.hpp"
#include "muse_glimmer/hip/native_ops.hpp"
#include "muse_glimmer/hip/numerics.hpp"

namespace muse_glimmer {
namespace {
using native::Check;
using numerics::Bf16;

// A long decode creates one attention plan per key count; bound the cache.
constexpr std::size_t kPlanLimit = 8192;

std::byte* At(native::DeviceBuffer& buffer, std::size_t offset_bytes) {
  return static_cast<std::byte*>(buffer.data()) + offset_bytes;
}
const std::byte* At(const native::DeviceBuffer& buffer,
                    std::size_t offset_bytes) {
  return static_cast<const std::byte*>(buffer.data()) + offset_bytes;
}

}  // namespace

struct HipEngine::Impl {
  HipEngineOptions options;
  TextConfig t;
  HipLoadReport report;
  std::size_t context = 0;
  std::size_t chunk = 0;
  float scale = 0.F;
  hipStream_t stream = nullptr;
  std::unique_ptr<DeviceModel> model;
  std::unique_ptr<native::Blas> blas;
  std::vector<native::DeviceBuffer> keys, values;
  native::DeviceBuffer cos_table, sin_table;
  native::DeviceBuffer ids, overrides, x, norm, branch, q, k, v, gate,
      attention, mlp_gate, mlp_up, tap;
  native::DeviceBuffer kept, head_in, head_norm, head_bf16, head_f32;
  std::vector<Bf16> host_rows;
  std::size_t length = 0;
  std::size_t kept_rows = 0;
  bool rows_valid = false;
  bool logits_cached = false;
  std::vector<float> last_logits;

  std::size_t H() const { return t.hidden; }
  std::size_t QW() const { return t.heads * t.head_dim; }
  std::size_t KW() const { return t.kv_heads * t.head_dim; }

  void Log(const std::string& message) const {
    if (options.log)
      options.log(message);
  }

  Impl(const UploadPlan& plan, HipEngineOptions settings)
      : options(std::move(settings)), t(plan.text) {
    if (!options.context || options.context > kMaxContext)
      throw std::invalid_argument("Muse-Glimmer context must be 1.." +
                                  std::to_string(kMaxContext));
    context = options.context;
    chunk = kv::PrefillChunkRows(context, t.heads, options.chunk_rows);
    scale = numerics::AttentionScale(t.head_dim);
    report.claim = PlanDeviceMemory(t, plan.weight_bytes, context, chunk,
                                    options.keep_all_rows);
    Log(DescribeMemory(report.claim));
    Check(hipMemGetInfo(&report.device_free_before, &report.device_total),
          "query Muse-Glimmer device memory");
    Log("Muse-Glimmer: device reports " +
        std::to_string(report.device_free_before) + " free of " +
        std::to_string(report.device_total) + " bytes before loading");
    Check(hipStreamCreate(&stream), "create Muse-Glimmer stream");
    try {
      model = std::make_unique<DeviceModel>(plan, options.log);
      report.resident_weight_bytes = model->ResidentBytes();
      report.load_seconds = model->upload_seconds();
      Log("Muse-Glimmer: uploaded " +
          std::to_string(report.resident_weight_bytes) + " weight bytes in " +
          std::to_string(report.load_seconds) + " s");
      blas = std::make_unique<native::Blas>();
      const auto cache_bytes = context * KW() * 2;
      keys.resize(t.layers);
      values.resize(t.layers);
      for (std::size_t l = 0; l < t.layers; ++l) {
        keys[l].Resize(cache_bytes);
        values[l].Resize(cache_bytes);
      }
      // RoPE tables for every position; one frequency set (the graph has a
      // single rotary module; layer_rope_theta only switches it on or off).
      const auto inverse =
          numerics::RopeInverseFrequencies(t.head_dim, t.rope_theta);
      std::vector<Bf16> cosines, sines;
      numerics::RopeTables(inverse, context, cosines, sines);
      cos_table.Upload(std::as_bytes(std::span(cosines)));
      sin_table.Upload(std::as_bytes(std::span(sines)));
      Reserve();
      Check(hipMemGetInfo(&report.device_free_after, &report.device_total),
            "query Muse-Glimmer device memory");
      Log("Muse-Glimmer: device reports " +
          std::to_string(report.device_free_after) +
          " bytes free after weights, caches and scratch");
    } catch (...) {
      Release();
      throw;
    }
  }
  ~Impl() { Release(); }

  void Release() noexcept {
    if (stream) {
      (void)hipStreamSynchronize(stream);
      (void)hipStreamDestroy(stream);
      stream = nullptr;
    }
  }

  void Reserve() {
    const auto r = chunk;
    ids.Resize(std::max<std::size_t>(r, 1) * 4);
    x.Resize(r * H() * 2);
    norm.Resize(r * H() * 2);
    branch.Resize(r * H() * 2);
    q.Resize(r * QW() * 2);
    gate.Resize(r * QW() * 2);
    attention.Resize(r * QW() * 2);
    k.Resize(r * KW() * 2);
    v.Resize(r * KW() * 2);
    mlp_gate.Resize(r * t.mlp * 2);
    mlp_up.Resize(r * t.mlp * 2);
    tap.Resize(r * H() * 4);
    kept.Resize((options.keep_all_rows ? context : 1) * H() * 2);
    head_in.Resize(kHeadBatchRows * H() * 2);
    head_norm.Resize(kHeadBatchRows * H() * 2);
    head_bf16.Resize(kHeadBatchRows * t.vocab * 2);
    head_f32.Resize(kHeadBatchRows * t.vocab * 4);
    blas->Reserve(report.claim.scores, report.claim.repeated_values);
  }

  const std::byte* KeyRow(std::size_t layer, std::size_t position) const {
    return At(keys[layer], kv::RowOffset(position, KW()) * 2);
  }
  const std::byte* ValueRow(std::size_t layer, std::size_t position) const {
    return At(values[layer], kv::RowOffset(position, KW()) * 2);
  }

  void Layer(std::size_t l, const kv::Chunk& c) {
    const auto& w = model->layer(l);
    const auto rows = c.rows;
    const auto rms = static_cast<float>(t.rms_eps);
    const auto post = static_cast<float>(t.post_norm_eps);
    auto& b = *blas;
    // Attention block: x + post_norm(o(attn(q, k, v) * sigmoid(gate))).
    native::CenteredRmsNorm(x.data(), w.input_norm.data(), norm.data(), rows,
                            H(), rms, stream);
    b.Linear(norm.data(), w.q.data(), q.data(), rows, QW(), H(), stream);
    b.Linear(norm.data(), w.k.data(), k.data(), rows, KW(), H(), stream);
    b.Linear(norm.data(), w.v.data(), v.data(), rows, KW(), H(), stream);
    b.Linear(norm.data(), w.gate.data(), gate.data(), rows, QW(), H(), stream);
    native::WeightlessRmsNorm(q.data(), q.data(), rows * t.heads, t.head_dim,
                              rms, static_cast<float>(t.qk_scale_factor),
                              stream);
    native::WeightlessRmsNorm(k.data(), k.data(), rows * t.kv_heads, t.head_dim,
                              rms, 1.F, stream);
    if (t.UsesRope(l))
      native::Rope(q.data(), k.data(), rows, t.heads, t.kv_heads, t.head_dim,
                   c.start, cos_table.data(), sin_table.data(), stream);
    native::WriteKv(k.data(), v.data(), keys[l].data(), values[l].data(), rows,
                    KW(), c.start, stream);
    const std::size_t window = t.kinds[l] == LayerKind::kSliding ? t.window : 0;
    const auto span = kv::ChunkKeys(c.start, rows, window);
    b.Attention(q.data(), KeyRow(l, span.lo), ValueRow(l, span.lo),
                attention.data(), rows, span.size(), t.heads, t.kv_heads,
                t.head_dim, scale, c.start, span.lo, window, stream, context);
    native::SigmoidGate(attention.data(), gate.data(), rows * QW(), stream);
    b.Linear(attention.data(), w.o.data(), branch.data(), rows, H(), QW(),
             stream);
    native::CenteredRmsNorm(branch.data(), w.post_attention_norm.data(),
                            branch.data(), rows, H(), post, stream);
    native::Add(x.data(), branch.data(), x.data(), rows * H(), stream);
    // MLP block: x + post_norm(down(silu(gate(n)) * up(n))).
    native::CenteredRmsNorm(x.data(), w.pre_feedforward_norm.data(),
                            norm.data(), rows, H(), rms, stream);
    b.Linear(norm.data(), w.mlp_gate.data(), mlp_gate.data(), rows, t.mlp, H(),
             stream);
    b.Linear(norm.data(), w.mlp_up.data(), mlp_up.data(), rows, t.mlp, H(),
             stream);
    native::SwiGlu(mlp_gate.data(), mlp_up.data(), mlp_gate.data(),
                   rows * t.mlp, stream);
    b.Linear(mlp_gate.data(), w.mlp_down.data(), branch.data(), rows, H(),
             t.mlp, stream);
    native::CenteredRmsNorm(branch.data(), w.post_feedforward_norm.data(),
                            branch.data(), rows, H(), post, stream);
    native::Add(x.data(), branch.data(), x.data(), rows * H(), stream);
  }

  // FP32 copy of tapped rows to the host; the only synchronisation inside a
  // forward.
  void Tap(float* destination, std::size_t first_row, std::size_t rows) {
    native::Bf16ToFloat(At(x, first_row * H() * 2),
                        static_cast<float*>(tap.data()), rows * H(), stream);
    Check(hipMemcpyAsync(destination, tap.data(), rows * H() * 4,
                         hipMemcpyDeviceToHost, stream),
          "read Muse-Glimmer tap");
    Check(hipStreamSynchronize(stream), "wait for Muse-Glimmer tap");
  }

  void Append(std::span<const std::int32_t> tokens, const AppendOptions& opts,
              TapOutput* taps) {
    kv::CheckAppend(length, tokens.size(), context);
    for (const auto id : tokens)
      if (id < 0 || static_cast<std::size_t>(id) >= t.vocab)
        throw std::invalid_argument("Muse-Glimmer token id " +
                                    std::to_string(id) +
                                    " outside the vocabulary");
    const auto n = tokens.size();
    std::vector<std::size_t> override_index;
    for (const auto& o : opts.overrides) {
      if (o.index >= n)
        throw std::invalid_argument(
            "Muse-Glimmer embedding override outside the appended ids");
      if (o.row.size() != H())
        throw std::invalid_argument(
            "Muse-Glimmer embedding override row has the wrong width");
      if (std::find(override_index.begin(), override_index.end(), o.index) !=
          override_index.end())
        throw std::invalid_argument(
            "Muse-Glimmer embedding override index repeated");
      override_index.push_back(o.index);
    }
    if (opts.taps.layer_mask >> t.layers)
      throw std::invalid_argument("Muse-Glimmer tap layer outside the model");
    if (opts.taps.Any() && !taps)
      throw std::invalid_argument("Muse-Glimmer taps requested without output");
    // Everything the forward reads from the host goes up before it starts.
    // hipMemcpy also orders after earlier work on this blocking stream.
    std::vector<std::uint32_t> host_ids(tokens.begin(), tokens.end());
    ids.Resize(n * 4);
    Check(hipMemcpy(ids.data(), host_ids.data(), n * 4, hipMemcpyHostToDevice),
          "upload Muse-Glimmer ids");
    if (!opts.overrides.empty()) {
      host_rows.resize(opts.overrides.size() * H());
      for (std::size_t j = 0; j < opts.overrides.size(); ++j)
        for (std::size_t i = 0; i < H(); ++i)
          host_rows[j * H() + i] =
              numerics::RoundBf16(opts.overrides[j].row[i]);
      overrides.Resize(host_rows.size() * 2);
      Check(hipMemcpy(overrides.data(), host_rows.data(), host_rows.size() * 2,
                      hipMemcpyHostToDevice),
            "upload Muse-Glimmer embedding overrides");
    }
    if (taps) {
      taps->rows = opts.taps.rows == TapRows::kLast ? 1 : n;
      taps->hidden = H();
      taps->layers.clear();
      for (std::size_t l = 0; l < t.layers; ++l)
        if (opts.taps.Wants(l))
          taps->layers.push_back({l, std::vector<float>(taps->rows * H())});
    }
    rows_valid = false;
    logits_cached = false;
    if (options.keep_all_rows)
      kept.Resize(n * H() * 2);
    const auto chunks = kv::SplitAppend(length, n, chunk);
    for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
      const auto& c = chunks[ci];
      const bool last_chunk = ci + 1 == chunks.size();
      native::Embedding(model->embedding(),
                        static_cast<const std::uint32_t*>(ids.data()) + c.begin,
                        x.data(), c.rows, H(), stream);
      native::WeightlessRmsNorm(x.data(), x.data(), c.rows, H(),
                                static_cast<float>(t.rms_eps), 1.F, stream);
      for (std::size_t j = 0; j < opts.overrides.size(); ++j) {
        const auto index = opts.overrides[j].index;
        if (index < c.begin || index >= c.begin + c.rows)
          continue;
        Check(hipMemcpyAsync(At(x, (index - c.begin) * H() * 2),
                             At(overrides, j * H() * 2), H() * 2,
                             hipMemcpyDeviceToDevice, stream),
              "place Muse-Glimmer embedding override");
      }
      std::size_t tap_index = 0;
      for (std::size_t l = 0; l < t.layers; ++l) {
        Layer(l, c);
        if (!opts.taps.Wants(l))
          continue;
        auto& out = taps->layers[tap_index++].values;
        if (opts.taps.rows == TapRows::kAll)
          Tap(out.data() + c.begin * H(), 0, c.rows);
        else if (last_chunk)
          Tap(out.data(), c.rows - 1, 1);
      }
      if (options.keep_all_rows)
        Check(hipMemcpyAsync(At(kept, c.begin * H() * 2), x.data(),
                             c.rows * H() * 2, hipMemcpyDeviceToDevice, stream),
              "keep Muse-Glimmer rows");
      else if (last_chunk)
        Check(hipMemcpyAsync(kept.data(), At(x, (c.rows - 1) * H() * 2),
                             H() * 2, hipMemcpyDeviceToDevice, stream),
              "keep Muse-Glimmer last row");
    }
    length += n;
    kept_rows = options.keep_all_rows ? n : 1;
    rows_valid = true;
    if (blas->AttentionPlanCount() > kPlanLimit) {
      Check(hipStreamSynchronize(stream), "wait before trimming plans");
      blas->TrimPlans(kPlanLimit / 2);
    }
  }

  // Final norm, head and softcap of `rows` BF16 residual rows (at most
  // kHeadBatchRows) into head_f32. The softcap is the model's BF16 one, or
  // with fp32_softcap the lens formula in FP32 (engine.hpp LensHeadReadout).
  void Head(const void* residual, std::size_t rows, bool fp32_softcap = false) {
    native::ScaledRmsNorm(residual, model->final_norm(), head_norm.data(), rows,
                          H(), static_cast<float>(t.rms_eps), stream);
    blas->Linear(head_norm.data(), model->head(), head_bf16.data(), rows,
                 t.vocab, H(), stream);
    if (fp32_softcap)
      native::SoftcapF32(head_bf16.data(), static_cast<float*>(head_f32.data()),
                         rows * t.vocab,
                         static_cast<float>(t.output_multiplier),
                         static_cast<float>(t.softcap), stream);
    else
      native::Softcap(head_bf16.data(), static_cast<float*>(head_f32.data()),
                      rows * t.vocab, static_cast<float>(t.output_multiplier),
                      static_cast<float>(t.softcap), stream);
  }

  void ReadHead(float* destination, std::size_t rows) {
    Check(hipMemcpyAsync(destination, head_f32.data(), rows * t.vocab * 4,
                         hipMemcpyDeviceToHost, stream),
          "read Muse-Glimmer logits");
    Check(hipStreamSynchronize(stream), "wait for Muse-Glimmer logits");
  }

  std::vector<float> LastLogits() {
    if (!rows_valid)
      throw std::logic_error(
          "Muse-Glimmer logits are not available: append first");
    if (!logits_cached) {
      last_logits.resize(t.vocab);
      Head(At(kept, (kept_rows - 1) * H() * 2), 1);
      ReadHead(last_logits.data(), 1);
      logits_cached = true;
    }
    return last_logits;
  }

  std::vector<float> AllLogits() {
    if (!options.keep_all_rows)
      throw std::logic_error(
          "Muse-Glimmer AllLogits needs an engine opened with keep_all_rows");
    if (!rows_valid)
      throw std::logic_error(
          "Muse-Glimmer logits are not available: append first");
    std::vector<float> result(kept_rows * t.vocab);
    for (std::size_t first = 0; first < kept_rows; first += kHeadBatchRows) {
      const auto rows = std::min(kHeadBatchRows, kept_rows - first);
      Head(At(kept, first * H() * 2), rows);
      ReadHead(result.data() + first * t.vocab, rows);
    }
    return result;
  }

  std::vector<std::vector<TopEntry>> HeadReadout(std::span<const float> rows,
                                                 std::size_t count,
                                                 std::size_t top,
                                                 bool fp32_softcap) {
    if (rows.size() != count * H())
      throw std::invalid_argument(
          "Muse-Glimmer readout rows have the wrong "
          "size");
    if (!top || top > t.vocab)
      throw std::invalid_argument("Muse-Glimmer readout k out of range");
    std::vector<std::vector<TopEntry>> result;
    result.reserve(count);
    std::vector<Bf16> staged(kHeadBatchRows * H());
    std::vector<float> probabilities(kHeadBatchRows * t.vocab);
    for (std::size_t first = 0; first < count; first += kHeadBatchRows) {
      const auto n = std::min(kHeadBatchRows, count - first);
      for (std::size_t i = 0; i < n * H(); ++i)
        staged[i] = numerics::RoundBf16(rows[first * H() + i]);
      Check(hipMemcpy(head_in.data(), staged.data(), n * H() * 2,
                      hipMemcpyHostToDevice),
            "upload Muse-Glimmer readout rows");
      Head(head_in.data(), n, fp32_softcap);
      native::SoftmaxRows(static_cast<float*>(head_f32.data()), n, t.vocab,
                          stream);
      ReadHead(probabilities.data(), n);
      for (std::size_t r = 0; r < n; ++r) {
        const auto best = numerics::TopKLowest(
            std::span<const float>(probabilities.data() + r * t.vocab, t.vocab),
            top);
        std::vector<TopEntry> entries;
        entries.reserve(best.size());
        for (const auto& [id, p] : best)
          entries.push_back({id, p});
        result.push_back(std::move(entries));
      }
    }
    return result;
  }
};

HipEngine::HipEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
HipEngine::~HipEngine() = default;

std::unique_ptr<HipEngine> HipEngine::Open(const ModelFiles& files,
                                           const HipEngineOptions& options) {
  return Open(PlanTextUpload(files), options);
}
std::unique_ptr<HipEngine> HipEngine::Open(const UploadPlan& plan,
                                           const HipEngineOptions& options) {
  return std::unique_ptr<HipEngine>(
      new HipEngine(std::make_unique<Impl>(plan, options)));
}

void HipEngine::Reset() {
  impl_->length = 0;
  impl_->rows_valid = false;
  impl_->logits_cached = false;
}
void HipEngine::Append(std::span<const std::int32_t> ids,
                       const AppendOptions& options, TapOutput* taps) {
  impl_->Append(ids, options, taps);
}
void HipEngine::Truncate(std::size_t n) {
  if (n > impl_->length)
    throw std::invalid_argument("Muse-Glimmer truncate past the length");
  if (n == impl_->length)
    return;
  impl_->length = n;
  impl_->rows_valid = false;
  impl_->logits_cached = false;
}
std::vector<float> HipEngine::LastLogits() {
  return impl_->LastLogits();
}
std::vector<float> HipEngine::AllLogits() {
  return impl_->AllLogits();
}
std::vector<std::vector<TopEntry>> HipEngine::HeadReadout(
    std::span<const float> rows, std::size_t count, std::size_t k) {
  return impl_->HeadReadout(rows, count, k, false);
}
std::vector<std::vector<TopEntry>> HipEngine::LensHeadReadout(
    std::span<const float> rows, std::size_t count, std::size_t k) {
  return impl_->HeadReadout(rows, count, k, true);
}
std::size_t HipEngine::ContextLimit() const {
  return impl_->context;
}
std::size_t HipEngine::Length() const {
  return impl_->length;
}
const TextConfig& HipEngine::text() const {
  return impl_->t;
}
std::size_t HipEngine::chunk_rows() const {
  return impl_->chunk;
}
const HipLoadReport& HipEngine::load_report() const {
  return impl_->report;
}
void HipEngine::Synchronize() {
  Check(hipStreamSynchronize(impl_->stream), "wait for Muse-Glimmer stream");
}

std::unique_ptr<Engine> CreateHipEngine(const ModelFiles& files,
                                        std::size_t context,
                                        std::string* error) {
  try {
    HipEngineOptions options;
    options.context = context ? context : kDefaultContext;
    return HipEngine::Open(files, options);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
  } catch (...) {
    if (error)
      *error = "Muse-Glimmer HIP engine: unknown failure";
  }
  return nullptr;
}

}  // namespace muse_glimmer
