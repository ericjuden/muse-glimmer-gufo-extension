// The Muse-Glimmer GGUF executor. Own work (MIT). The structure (Impl, the
// memory claim before allocation, chunked appends, the tap sink with a
// synchronisation only at tapped layers, kept rows for logits) follows this
// repository's hip/engine_hip.hip; the graph is llama.cpp b11719
// src/models/muse-glimmer.cpp (docs/MODEL-CONTRACTS.md, "GGUF graph"); the
// projections run through the vendored Gufo K-quant kernels
// (third_party/gufo-qwen-kernels) via gguf_ops; with the fast prefill on,
// the chunks of long appends through prefill_fast (BF16, hipBLASLt).
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

#include "muse_glimmer/gguf/gguf_engine.hpp"
#include "muse_glimmer/gguf/hip/gguf_device_model.hpp"
#include "muse_glimmer/gguf/hip/gguf_engine_hip.hpp"
#include "muse_glimmer/gguf/hip/gguf_ops.hpp"
#include "muse_glimmer/gguf/hip/prefill_fast.hpp"
#include "muse_glimmer/gguf/hip/w4a8.hpp"
#include "muse_glimmer/hip/native_ops.hpp"

namespace muse_glimmer {
namespace {
using native::Check;
namespace plan = gguf_plan;
using S = GgufStage;

float* F(native::DeviceBuffer& buffer, std::size_t offset_floats = 0) {
  return static_cast<float*>(buffer.data()) + offset_floats;
}

void Zero(native::DeviceBuffer& buffer) {
  if (buffer.size())
    Check(hipMemset(buffer.data(), 0, buffer.size()),
          "clear Muse-Glimmer GGUF scratch");
}

std::vector<TopEntry> TopLowest(std::span<const float> p, std::size_t k) {
  std::vector<std::int32_t> order(p.size());
  for (std::size_t i = 0; i < p.size(); ++i)
    order[i] = static_cast<std::int32_t>(i);
  const auto better = [&](std::int32_t a, std::int32_t b) {
    return p[a] > p[b] || (p[a] == p[b] && a < b);
  };
  k = std::min(k, p.size());
  std::partial_sort(order.begin(), order.begin() + static_cast<long>(k),
                    order.end(), better);
  std::vector<TopEntry> top;
  top.reserve(k);
  for (std::size_t i = 0; i < k; ++i)
    top.push_back({order[i], p[order[i]]});
  return top;
}

}  // namespace

struct GgufEngine::Impl {
  GgufEngineOptions options;
  GgufTextConfig t;
  GgufLoadReport report;
  std::size_t context = 0;
  float scale = 0.F;
  hipStream_t stream = nullptr;
  std::unique_ptr<GgufDeviceModel> model;
  std::vector<native::DeviceBuffer> keys, values;
  native::DeviceBuffer cos_table, sin_table;
  native::DeviceBuffer ids, overrides, x, norm, branch, q, k, v, gate,
      attention, mlp_gate, mlp_up;
  native::DeviceBuffer kept, head_in, head_norm, head_out, head_ids;
  w4a8::Workspace int8_input;
  bool uniform_q4 = false;  // All target matrices passed the device scan.
  native::DeviceBuffer q8k_input;  // emulate_q8k_activations only
  // Fast prefill (options.prefill == kFast only): its plan, scratch and
  // hipBLASLt route, and whether the chunk being computed takes it.
  plan::FastPrefillPlan fast_plan;
  std::unique_ptr<prefill_fast::FastPrefill> fast;
  bool fast_chunk = false;
  GgufProfiler profiler;
  std::size_t length = 0;
  // Kept residual rows (after the last layer, before the final norm) of the
  // last Append: positions kept_first .. kept_first + kept_count - 1.
  std::size_t kept_first = 0;
  std::size_t kept_count = 0;
  std::size_t append_rows = 0;  // rows of the last Append; 0 after Truncate
  std::size_t last_row = 0;     // position LastLogits reads
  bool rows_valid = false;
  bool logits_cached = false;
  std::vector<float> last_logits;

  // The other sequences' share of the fields above (GgufEngineOptions::
  // sequences): BindSequence swaps the bound one out and the next one in.
  // stash[bound] is an empty placeholder while `bound` is bound.
  struct Sequence {
    std::vector<native::DeviceBuffer> keys, values;
    native::DeviceBuffer kept;
    std::size_t length = 0, kept_first = 0, kept_count = 0, append_rows = 0,
                last_row = 0;
    bool rows_valid = false, logits_cached = false;
    std::vector<float> last_logits;
  };
  std::vector<Sequence> stash;
  std::size_t bound = 0;

  void Swap(Sequence& s) {
    using std::swap;
    swap(keys, s.keys);
    swap(values, s.values);
    swap(kept, s.kept);
    swap(length, s.length);
    swap(kept_first, s.kept_first);
    swap(kept_count, s.kept_count);
    swap(append_rows, s.append_rows);
    swap(last_row, s.last_row);
    swap(rows_valid, s.rows_valid);
    swap(logits_cached, s.logits_cached);
    swap(last_logits, s.last_logits);
  }
  void BindSequence(std::size_t i) {
    if (i >= stash.size())
      throw std::out_of_range("Muse-Glimmer GGUF: no sequence " +
                              std::to_string(i));
    if (i == bound)
      return;
    Swap(stash[bound]);
    Swap(stash[i]);
    bound = i;
  }
  // Sequence `to` takes the first n positions of `from`. Binary16 rows are
  // stored by position (tiles of 64 keys, values row by row), so whole
  // tiles covering n suffice; the packed global layers are copied whole.
  void CopySequence(std::size_t from, std::size_t to, std::size_t n) {
    if (from >= stash.size() || to >= stash.size() || from == to)
      throw std::out_of_range("Muse-Glimmer GGUF: bad sequence copy");
    auto& source = from == bound ? keys : stash[from].keys;
    auto& source_v = from == bound ? values : stash[from].values;
    auto& target = to == bound ? keys : stash[to].keys;
    auto& target_v = to == bound ? values : stash[to].values;
    auto& source_length = from == bound ? length : stash[from].length;
    if (n > source_length)
      throw std::invalid_argument("Muse-Glimmer GGUF: copy past the length");
    const auto tiles = (n + plan::kAttentionTile - 1) / plan::kAttentionTile *
                       plan::kAttentionTile;
    for (std::size_t l = 0; l < t.layers; ++l) {
      const auto bytes = Packed(l) ? source[l].size()
                                   : std::min(tiles * CacheRowBytes(l),
                                              source[l].size());
      Check(hipMemcpyAsync(target[l].data(), source[l].data(), bytes,
                           hipMemcpyDeviceToDevice, stream),
            "copy Muse-Glimmer sequence keys");
      Check(hipMemcpyAsync(target_v[l].data(), source_v[l].data(), bytes,
                           hipMemcpyDeviceToDevice, stream),
            "copy Muse-Glimmer sequence values");
    }
    if (to == bound) {
      length = n;
      append_rows = 0;
      rows_valid = false;
      logits_cached = false;
    } else {
      auto& s = stash[to];
      s.length = n;
      s.append_rows = 0;
      s.rows_valid = false;
      s.logits_cached = false;
    }
  }
  // Sequences 1.. get caches and kept rows of the sizes sequence 0 has.
  void AllocateSequences() {
    stash.resize(options.sequences);
    for (std::size_t i = 1; i < stash.size(); ++i) {
      auto& s = stash[i];
      s.keys.resize(keys.size());
      s.values.resize(values.size());
      for (std::size_t l = 0; l < keys.size(); ++l) {
        s.keys[l].Resize(keys[l].size());
        s.values[l].Resize(values[l].size());
      }
      s.kept.Resize(kept.size());
      Zero(s.kept);
    }
  }

  std::size_t H() const { return t.hidden; }
  std::size_t QW() const { return t.q_width(); }
  std::size_t KW() const { return t.kv_width(); }
  bool Packed(std::size_t layer) const {
    return options.q4_kv && !t.Sliding(layer);
  }
  std::size_t CacheRowBytes(std::size_t layer) const {
    return Packed(layer) ? plan::kGlobalKvRowBytes
                         : KW() * (options.kv_fp32 ? 4 : 2);
  }
  std::size_t KeepCapacity() const {
    return options.keep_all_rows ? std::max(context, plan::kKeepRows)
                                 : plan::kKeepRows;
  }

  void Log(const std::string& message) const {
    if (options.log)
      options.log(message);
  }

  Impl(const GgufFiles& files, GgufEngineOptions settings)
      : options(std::move(settings)), t(files.config) {
    if (!options.context || options.context > plan::kMaxContext)
      throw std::invalid_argument("Muse-Glimmer GGUF context must be 1.." +
                                  std::to_string(plan::kMaxContext));
    context = options.context;
    if (options.emulate_llama_cpu_attention &&
        (options.kv_fp32 || options.q4_kv))
      throw std::invalid_argument(
          "Muse-Glimmer GGUF: the llama.cpp attention emulation needs the "
          "binary16 cache");
    if (t.head_dim < 64 || t.head_dim > 256 || t.head_dim % 32 ||
        t.heads % t.kv_heads || t.hidden % 16 || t.mlp % 16)
      throw std::invalid_argument(
          "Muse-Glimmer GGUF engine: unsupported dimensions");
    float theta = 0.F;
    for (std::size_t l = 0; l < t.layers; ++l) {
      if (!t.UsesRope(l))
        continue;
      if (theta != 0.F && t.RopeTheta(l) != theta)
        throw std::invalid_argument(
            "Muse-Glimmer GGUF engine: RoPE layers with different bases");
      theta = t.RopeTheta(l);
    }
    scale = 1.0F / std::sqrt(static_cast<float>(t.head_dim));
    if (options.sequences < 1)
      throw std::invalid_argument("Muse-Glimmer GGUF: at least one sequence");
    report.claim =
        plan::PlanMemory(t, files.weight_bytes, context, options.kv_fp32,
                         options.keep_all_rows, options.q4_kv);
    report.claim.kv_cache *= options.sequences;
    report.claim.kept_rows *= options.sequences;
    const bool check_uniform = w4a8::IsUniformCandidate(files);
    if (options.w4a8) {
      if (options.prefill == PrefillRoute::kFast ||
          options.emulate_q8k_activations)
        throw std::invalid_argument(
            "Muse-Glimmer W4A8 cannot combine with fast prefill or Q8_K "
            "emulation");
      if (!check_uniform)
        throw std::invalid_argument(
            "Muse-Glimmer W4A8 requires a complete 1.5 target with all "
            "matrices in Q4_K");
      report.claim.activations += w4a8::Workspace::kBytes;
    }
    if (options.prefill == PrefillRoute::kFast) {
      if (options.emulate_q8k_activations)
        throw std::invalid_argument(
            "Muse-Glimmer GGUF: the Q8_K activation emulation is for the "
            "exact route only");
      if (!options.fast_min_rows ||
          options.fast_min_rows > options.fast_chunk_rows)
        throw std::invalid_argument(
            "Muse-Glimmer GGUF fast prefill: the minimum rows must be "
            "1..chunk rows");
      fast_plan = plan::PlanFastPrefill(t, options.fast_chunk_rows);
      report.claim.fast_prefill = fast_plan.Total();
      Log(plan::DescribeFastPrefill(fast_plan) + "; appends of at least " +
          std::to_string(options.fast_min_rows) + " rows");
    }
    Log(plan::DescribeMemory(report.claim, context, options.kv_fp32,
                             options.q4_kv));
    Check(hipMemGetInfo(&report.device_free_before, &report.device_total),
          "query Muse-Glimmer device memory");
    Log("Muse-Glimmer GGUF: device reports " +
        std::to_string(report.device_free_before) + " free of " +
        std::to_string(report.device_total) + " bytes before loading");
    Check(hipStreamCreate(&stream), "create Muse-Glimmer GGUF stream");
    profiler = GgufProfiler(options.stage_timers, [this] {
      Check(hipStreamSynchronize(stream), "wait for Muse-Glimmer GGUF stage");
    });
    try {
      model = std::make_unique<GgufDeviceModel>(files, options.log);
      if (check_uniform) {
        std::vector<GgufDeviceTensor> matrices;
        for (const auto& weight : files.tensors)
          if (!IsVectorRole(weight.role))
            matrices.push_back(model->Get(weight.role, weight.layer));
        uniform_q4 = w4a8::HasUniformGroups(matrices, stream);
        if (!uniform_q4 && options.w4a8)
          throw std::invalid_argument(
              "Muse-Glimmer W4A8 requires finite uniform Q4_K groups");
        Log(uniform_q4 ? "Muse-Glimmer GGUF: verified uniform 1.5 Q4_K groups"
                       : "Muse-Glimmer GGUF: using generic Q4_K kernels");
      }
      // Fast prefill dequantizes the original GGUF. Leave its weights and
      // the diagnostic wide-only controls in the original layout.
      if (options.w4a8 ||
          (uniform_q4 && options.prefill == PrefillRoute::kExact &&
           options.narrow_rows && !options.emulate_q8k_activations)) {
        const auto start = std::chrono::steady_clock::now();
        model->RepackLayers(
            options.w4a8 ? GgufLayout::kW4A8 : GgufLayout::kCompact, stream);
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
        if (options.w4a8)
          int8_input.Allocate(stream);
        Log(std::string("Muse-Glimmer GGUF: ") +
            (options.w4a8 ? "W4A8 enabled for target projections and head, "
                          : "compact FP32 path, ") +
            "layer matrices repacked in " + std::to_string(seconds) + " s");
      }
      report.resident_weight_bytes = model->ResidentBytes();
      report.load_seconds = model->upload_seconds();
      Log("Muse-Glimmer GGUF: uploaded " +
          std::to_string(report.resident_weight_bytes) + " weight bytes in " +
          std::to_string(report.load_seconds) + " s");
      keys.resize(t.layers);
      values.resize(t.layers);
      for (std::size_t l = 0; l < t.layers; ++l) {
        const auto cache_bytes = context * CacheRowBytes(l);
        keys[l].Resize(cache_bytes);
        values[l].Resize(cache_bytes);
      }
      std::vector<float> cosines, sines;
      plan::RopeTables(theta != 0.F ? theta : t.rope_theta, t.head_dim, context,
                       cosines, sines);
      cos_table.Upload(std::as_bytes(std::span(cosines)));
      sin_table.Upload(std::as_bytes(std::span(sines)));
      Reserve();
      AllocateSequences();
      Check(hipMemGetInfo(&report.device_free_after, &report.device_total),
            "query Muse-Glimmer device memory");
      Log("Muse-Glimmer GGUF: device reports " +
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
    for (auto event : events)
      (void)hipEventDestroy(event);
    events.clear();
  }

  // ---- M4 (verify): the round profile (GgufEngineOptions::profile) ----
  // Events around the projections and the attention of a profiled verify
  // append; nothing is recorded otherwise.
  struct Span {
    std::size_t begin = 0;  // index into events; end is begin + 1
    bool attention = false;
  };
  std::vector<hipEvent_t> events;
  std::vector<Span> spans;
  bool spans_on = false;

  bool Profiling() const {
    return options.profile && options.profile->active();
  }
  void Sync() {
    Check(hipStreamSynchronize(stream), "wait for Muse-Glimmer GGUF stream");
  }
  hipEvent_t Event(std::size_t i) {
    while (events.size() <= i) {
      hipEvent_t event = nullptr;
      Check(hipEventCreate(&event), "create Muse-Glimmer profile event");
      events.push_back(event);
    }
    return events[i];
  }
  template<class F>
  void Timed(bool attention, const F& body) {
    if (!spans_on) {
      body();
      return;
    }
    const auto at = spans.size() * 2;
    Check(hipEventRecord(Event(at), stream), "record Muse-Glimmer event");
    body();
    Check(hipEventRecord(Event(at + 1), stream), "record Muse-Glimmer event");
    spans.push_back({at, attention});
  }
  RoundProfile::Clock::time_point ForwardStart() {
    Sync();
    spans.clear();
    spans_on = true;
    return RoundProfile::Clock::now();
  }
  void ForwardEnd(RoundProfile::Clock::time_point start, std::size_t rows) {
    Sync();
    spans_on = false;
    auto& p = *options.profile;
    p.Add(ProfileStage::kTargetForward,
          std::chrono::duration<double>(RoundProfile::Clock::now() - start)
              .count(),
          rows);
    for (const auto& span : spans) {
      float ms = 0.F;
      Check(
          hipEventElapsedTime(&ms, events[span.begin], events[span.begin + 1]),
          "read Muse-Glimmer profile event");
      (span.attention ? p.attention_seconds : p.projection_seconds) +=
          1e-3 * static_cast<double>(ms);
    }
    spans.clear();
  }
  template<class F>
  void Stage(ProfileStage stage, std::size_t rows, const F& body) {
    ProfiledStage(options.profile, stage, rows, [this] { Sync(); }, body);
  }
  // ---- end M4 (verify) ----

  void Reserve() {
    // The fast route's chunks use the same buffers, sized for its chunk.
    const auto r =
        fast_plan.chunk_rows ? fast_plan.chunk_rows : plan::kChunkRows;
    const auto f = sizeof(float);
    ids.Resize(r * 4);
    x.Resize(r * H() * f);
    norm.Resize(r * H() * f);
    branch.Resize(r * H() * f);
    q.Resize(r * QW() * f);
    gate.Resize(r * QW() * f);
    attention.Resize(r * QW() * f);
    k.Resize(r * KW() * f);
    v.Resize(r * KW() * f);
    mlp_gate.Resize(r * t.mlp * f);
    mlp_up.Resize(r * t.mlp * f);
    overrides.Resize(r * H() * f);
    kept.Resize(KeepCapacity() * H() * f);
    head_in.Resize(plan::kHeadRows * H() * f);
    head_norm.Resize(plan::kHeadRows * H() * f);
    head_out.Resize(plan::kHeadRows * t.vocab * f);
    head_ids.Resize(plan::kHeadRows * 4);
    if (options.emulate_q8k_activations)
      q8k_input.Resize(r * std::max({H(), QW(), t.mlp}) * f);
    // Padding rows of a group of sixteen are computed and ignored; clearing
    // once keeps them finite and the runs reproducible.
    for (auto* buffer :
         {&x, &norm, &branch, &q, &gate, &attention, &k, &v, &mlp_gate, &mlp_up,
          &kept, &head_in, &head_norm, &q8k_input})
      Zero(*buffer);
    if (fast_plan.chunk_rows) {
      fast = std::make_unique<prefill_fast::FastPrefill>(
          t, fast_plan, options.fast_float_output, options.log);
      report.fast_output =
          fast->output_mode() == prefill_fast::OutputMode::kFloat
              ? "fp32"
              : "bf16-widened";
      report.fast_allocated_bytes = fast->AllocatedBytes();
    }
  }

  // A one-row product goes through the single-row GEMV when gemv_decode is
  // set (same bits as the sixteen-row kernel: gpu.q4_kernels); otherwise
  // every product is a padded sixteen-row launch.
  void Project(const GgufDeviceTensor& w, const float* in, float* out,
               std::size_t rows, std::size_t padded_rows) {
    // (1) Fast prefill: a chunk of a long append under PrefillRoute::kFast
    // (plans/muse-quant-2.md section 1.2, dispatch order).
    if (fast_chunk) {
      fast->Project(w, in, out, rows, stream, profiler);
      return;
    }
    // Mixed-quant models can use several widths in a single verify pass.
    if (spans_on)
      options.profile->AddWidth(plan::LaunchWidth(rows, options.gemv_decode,
                                                  options.narrow_rows, w.type));
    if (options.emulate_q8k_activations) {
      gguf_ops::Q8KRoundTrip(in, F(q8k_input), rows, w.cols, stream);
      in = F(q8k_input);
    }
    const bool single = options.gemv_decode && rows == 1;
    if (single && !uniform_q4) {
      gguf_ops::Gemv(w.type, w.data, in, out, w.rows, w.cols, stream);
      return;
    }
    // M4: with narrow_rows, up to 9 rows at the narrow widths (plan
    // muse-quant-2, section 1.2, step 3); otherwise the 0.3.0 launch.
    Timed(false, [&] {
      // SetNarrowRows may change the launch width after upload. The
      // stored layout must still select the matching weight reader.
      if (options.narrow_rows || single || w.layout != GgufLayout::kCanonical)
        gguf_ops::KQuantMatmul(
            w.type, w.data, in, out, w.rows, w.cols, rows,
            gguf_ops::MatmulRoute{single, options.narrow_rows, options.grouped,
                                  uniform_q4, w.layout},
            stream);
      else
        gguf_ops::KQuantMatmul(w.type, w.data, in, out, w.rows, w.cols,
                               padded_rows, options.grouped, stream);
    });
  }

  // In W4A8 mode the norm stage produces the shared packed input directly.
  void InputNorm(const float* input, const float* weight, float* normalized,
                 std::size_t rows, GgufLayout layout) {
    if (options.w4a8)
      int8_input.Prepare(input, rows, H(), stream, weight, t.rms_eps, layout);
    else
      gguf_ops::RmsNorm(input, weight, normalized, rows, H(), t.rms_eps,
                        stream);
  }

  // A projection timed as its matrix kind (the stage timers only).
  void ProjectAs(S stage, const GgufDeviceTensor& w, const float* in,
                 float* out, std::size_t rows, std::size_t padded_rows) {
    auto timed = profiler.Time(stage);
    if (options.w4a8) {
      // Q/K/V/gate and FFN gate/up consume the preceding InputNorm.
      // Only attention output and FFN down have independent inputs.
      if (spans_on)
        options.profile->AddWidth(plan::LaunchWidth(rows, true, true, w.type));
      Timed(false, [&] {
        if (stage == S::kProductAttnOut || stage == S::kProductFfnDown) {
          const auto* other = stage == S::kProductAttnOut ? F(gate) : F(mlp_up);
          int8_input.Prepare(in, rows, w.cols, stream, nullptr, 0.F, w.layout,
                             other);
        }
        int8_input.Project(w, out, stream);
      });
      return;
    }
    Project(w, in, out, rows, padded_rows);
  }

  // Keep the four independent calls when per-projection timers need
  // separate events, or the stored bytes require a different reader.
  bool TryGroupedProjections(int layer, std::size_t rows) {
    if (!uniform_q4 || options.stage_timers || fast_chunk)
      return false;
    if (!options.w4a8 && (!options.narrow_rows || rows < 2 ||
                          (rows > 16 && !(rows == 64 && options.grouped))))
      return false;
    const auto& query = model->Get(GgufRole::kAttnQ, layer);
    if (query.layout !=
        (options.w4a8 ? GgufLayout::kW4A8 : GgufLayout::kCompact))
      return false;
    const auto width = plan::LaunchWidth(rows, true, true, query.type);
    const std::array weights{query, model->Get(GgufRole::kAttnGate, layer),
                             model->Get(GgufRole::kAttnK, layer),
                             model->Get(GgufRole::kAttnV, layer)};
    const std::array outputs{F(q), F(gate), F(k), F(v)};
    if (spans_on)
      for (unsigned i = 0; i < 4; ++i)
        options.profile->AddWidth(width);
    Timed(false, [&] {
      if (options.w4a8)
        int8_input.ProjectAttention(weights, outputs, stream);
      else
        gguf_ops::ProjectAttention(weights, F(norm), outputs,
                                   rows == 64 ? 64 : width, stream);
    });
    return true;
  }

  void Layer(std::size_t l, const plan::Chunk& c, float* tap = nullptr,
             std::size_t tap_stride = 0) {
    const auto L = static_cast<int>(l);
    const auto& m = *model;
    const auto rows = c.rows;
    const auto padded = plan::PaddedRows(rows);
    const auto eps = t.rms_eps;
    const auto post = t.post_norm_eps;
    // muse-glimmer.cpp:91-139: attn_norm, q/k/v and the gate from the same
    // normed rows, RMS q/k norms with their weights, RoPE on sliding layers,
    // attention, sigmoid gate, output projection.
    {
      auto timed = profiler.Time(S::kNorms);
      InputNorm(F(x), m.Get(GgufRole::kAttnNorm, L).f32(), F(norm), rows,
                m.Get(GgufRole::kAttnQ, L).layout);
    }
    if (!TryGroupedProjections(L, rows)) {
      ProjectAs(S::kProductQ, m.Get(GgufRole::kAttnQ, L), F(norm), F(q), rows,
                padded);
      ProjectAs(S::kProductK, m.Get(GgufRole::kAttnK, L), F(norm), F(k), rows,
                padded);
      ProjectAs(S::kProductV, m.Get(GgufRole::kAttnV, L), F(norm), F(v), rows,
                padded);
      ProjectAs(S::kProductGate, m.Get(GgufRole::kAttnGate, L), F(norm),
                F(gate), rows, padded);
    }
    const bool paired = t.head_dim == 128 && t.heads == 32 && t.kv_heads == 2 &&
                        !options.kv_fp32 && !Packed(l);
    const bool tiled_keys = paired && !options.emulate_llama_cpu_attention &&
                            context % gguf_ops::kTargetKeyTile == 0;
    if (paired) {
      auto timed = profiler.Time(S::kNorms);
      gguf_ops::PrepareHeads128(
          F(q), F(k), F(v), m.Get(GgufRole::kAttnQNorm, L).f32(),
          m.Get(GgufRole::kAttnKNorm, L).f32(), keys[l].data(),
          values[l].data(), rows, c.start, eps,
          t.UsesRope(l) ? F(cos_table) : nullptr,
          t.UsesRope(l) ? F(sin_table) : nullptr, stream, tiled_keys);
    } else {
      {
        auto timed = profiler.Time(S::kNorms);
        gguf_ops::HeadRmsNorm(F(q), m.Get(GgufRole::kAttnQNorm, L).f32(), rows,
                              t.heads, t.head_dim, QW(), eps, stream);
        gguf_ops::HeadRmsNorm(F(k), m.Get(GgufRole::kAttnKNorm, L).f32(), rows,
                              t.kv_heads, t.head_dim, KW(), eps, stream);
      }
      if (t.UsesRope(l)) {
        auto timed = profiler.Time(S::kRope);
        gguf_ops::RopeNorm(F(q), F(k), rows, t.heads, t.kv_heads, t.head_dim,
                           c.start, F(cos_table), F(sin_table), stream);
      }
      {
        auto timed = profiler.Time(S::kKvWrite);
        if (Packed(l))
          gguf_ops::WriteGlobalKv(F(k), F(v), keys[l].data(), values[l].data(),
                                  rows, c.start, stream);
        else
          gguf_ops::WriteKv(F(k), F(v), keys[l].data(), values[l].data(), rows,
                            KW(), c.start, options.kv_fp32, stream);
      }
    }
    {
      auto timed = profiler.Time(S::kAttention);
      if (Packed(l))
        Timed(true, [&] {
          gguf_ops::GlobalKvAttention(F(q), keys[l].data(), values[l].data(),
                                      F(attention), rows, c.start, scale,
                                      stream);
        });
      else if (tiled_keys)
        Timed(true, [&] {
          gguf_ops::TiledAttention128(
              F(q), keys[l].data(), values[l].data(), F(attention), rows,
              c.start, t.Sliding(l) ? t.window : 0, scale, stream);
        });
      else if (options.emulate_llama_cpu_attention)
        gguf_ops::AttentionLlamaCpuF16(
            F(q), keys[l].data(), values[l].data(), F(attention), rows, c.start,
            t.heads, t.kv_heads, t.head_dim, t.Sliding(l) ? t.window : 0, scale,
            stream);
      else
        Timed(true, [&] {
          gguf_ops::Attention(F(q), keys[l].data(), values[l].data(),
                              F(attention), rows, c.start, t.heads, t.kv_heads,
                              t.head_dim, t.Sliding(l) ? t.window : 0, scale,
                              options.kv_fp32, stream);
        });
    }
    if (!options.w4a8) {
      auto timed = profiler.Time(S::kElementwise);
      gguf_ops::SigmoidMul(F(attention), F(gate), rows * QW(), stream);
    }
    ProjectAs(S::kProductAttnOut, m.Get(GgufRole::kAttnOutput, L), F(attention),
              F(branch), rows, padded);
    // :141-150 post-attention norm (eps 1e-8), residual add.
    {
      auto timed = profiler.Time(S::kNorms);
      gguf_ops::PostNormAdd(F(branch), m.Get(GgufRole::kPostAttnNorm, L).f32(),
                            F(x), rows, H(), post, stream);
    }
    // :153-170 ffn_norm, SwiGLU (down(silu(gate) * up)), post norm, add.
    {
      auto timed = profiler.Time(S::kNorms);
      InputNorm(F(x), m.Get(GgufRole::kFfnNorm, L).f32(), F(norm), rows,
                m.Get(GgufRole::kFfnGate, L).layout);
    }
    const auto& ffn_gate = m.Get(GgufRole::kFfnGate, L);
    const auto& ffn_up = m.Get(GgufRole::kFfnUp, L);
    // Compact weights exist only on the verified FP32 path. Keep the
    // individual products for per-stage timers and other launch widths.
    if (ffn_gate.layout == GgufLayout::kCompact && options.narrow_rows &&
        !options.stage_timers && rows >= 2 &&
        (rows <= 16 || (rows == 64 && options.grouped))) {
      const auto width = plan::LaunchWidth(rows, true, true, ffn_gate.type);
      if (spans_on) {
        options.profile->AddWidth(width);
        options.profile->AddWidth(width);
      }
      Timed(false, [&] {
        gguf_ops::ProjectSwiGlu(ffn_gate, ffn_up, F(norm), F(mlp_gate),
                                rows == 64 ? 64 : width, stream);
      });
    } else {
      ProjectAs(S::kProductFfnGate, ffn_gate, F(norm), F(mlp_gate), rows,
                padded);
      ProjectAs(S::kProductFfnUp, ffn_up, F(norm), F(mlp_up), rows, padded);
      if (!options.w4a8) {
        auto timed = profiler.Time(S::kElementwise);
        gguf_ops::SwiGlu(F(mlp_gate), F(mlp_up), rows * t.mlp, stream);
      }
    }
    ProjectAs(S::kProductFfnDown, m.Get(GgufRole::kFfnDown, L), F(mlp_gate),
              F(branch), rows, padded);
    {
      auto timed = profiler.Time(S::kNorms);
      gguf_ops::PostNormAdd(F(branch), m.Get(GgufRole::kPostFfwNorm, L).f32(),
                            F(x), rows, H(), post, stream, tap, tap_stride);
    }
  }

  // FP32 copy of tapped rows to the host; the only synchronisation inside a
  // forward.
  void Tap(float* destination, std::size_t first_row, std::size_t rows) {
    auto timed = profiler.Time(S::kTaps);
    Check(hipMemcpyAsync(destination, F(x, first_row * H()),
                         rows * H() * sizeof(float), hipMemcpyDeviceToHost,
                         stream),
          "read Muse-Glimmer GGUF tap");
    Check(hipStreamSynchronize(stream), "wait for Muse-Glimmer GGUF tap");
  }

  void CheckIds(std::span<const std::int32_t> tokens) const {
    for (const auto id : tokens)
      if (id < 0 || static_cast<std::size_t>(id) >= t.vocab)
        throw std::invalid_argument("Muse-Glimmer token id " +
                                    std::to_string(id) +
                                    " outside the vocabulary");
  }

  void UploadIds(std::span<const std::int32_t> tokens) {
    std::vector<std::uint32_t> host(tokens.begin(), tokens.end());
    ids.Resize(host.size() * 4);
    // hipMemcpy orders after earlier work on this blocking stream.
    Check(hipMemcpy(ids.data(), host.data(), host.size() * 4,
                    hipMemcpyHostToDevice),
          "upload Muse-Glimmer GGUF ids");
  }

  // muse-glimmer.cpp:68-69: the dequantized embedding row, then the
  // weightless RMS norm (no embedding scale).
  void Embed(std::size_t first, std::size_t rows, float* out) {
    const auto& e = model->Get(GgufRole::kTokenEmbd);
    gguf_ops::EmbedRows(e.type, e.data, e.row_bytes,
                        static_cast<const std::uint32_t*>(ids.data()) + first,
                        out, rows, H(), t.rms_eps, stream);
  }

  void Append(std::span<const std::int32_t> tokens, const AppendOptions& opts,
              TapOutput* taps) {
    const auto chunks =
        options.prefill == PrefillRoute::kFast
            ? plan::SplitFastAppend(length, tokens.size(), context,
                                    options.fast_chunk_rows,
                                    options.fast_min_rows)
            : plan::SplitAppend(length, tokens.size(), context);
    CheckIds(tokens);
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
    float* const device = taps ? taps->device.data : nullptr;
    const auto stride =
        static_cast<std::size_t>(std::popcount(opts.taps.layer_mask)) * H();
    if (device && (!stride || opts.taps.rows != TapRows::kAll ||
                   taps->device.elements != n * stride))
      throw std::invalid_argument("Muse-Glimmer invalid device tap layout");
    if (!n)
      return;
    const bool profiled = Profiling();  // M4: the verify forward's time
    const auto profile_start =
        profiled ? ForwardStart() : RoundProfile::Clock::time_point{};
    UploadIds(tokens);
    if (!opts.overrides.empty()) {
      std::vector<float> host(opts.overrides.size() * H());
      for (std::size_t j = 0; j < opts.overrides.size(); ++j)
        std::copy(opts.overrides[j].row.begin(), opts.overrides[j].row.end(),
                  host.begin() + static_cast<long>(j * H()));
      overrides.Resize(host.size() * sizeof(float));
      Check(hipMemcpy(overrides.data(), host.data(), host.size() * 4,
                      hipMemcpyHostToDevice),
            "upload Muse-Glimmer embedding overrides");
    }
    if (taps) {
      taps->rows = opts.taps.rows == TapRows::kLast ? 1 : n;
      taps->hidden = H();
      taps->layers.clear();
      for (std::size_t l = 0; l < t.layers; ++l)
        if (!device && opts.taps.Wants(l))
          taps->layers.push_back({l, std::vector<float>(taps->rows * H())});
    }
    rows_valid = false;
    logits_cached = false;
    append_rows = 0;
    const auto keep = options.keep_all_rows ? n : std::min(n, plan::kKeepRows);
    const auto keep_begin = n - keep;  // append-relative
    if (keep > KeepCapacity())
      throw std::logic_error("Muse-Glimmer GGUF: kept rows exceed capacity");
    if (fast && chunks.front().fast)
      fast->BeginAppend(stream);
    for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
      const auto& c = chunks[ci];
      const bool last_chunk = ci + 1 == chunks.size();
      fast_chunk = c.fast;
      {
        auto timed = profiler.Time(S::kEmbed);
        Embed(c.begin, c.rows, F(x));
        for (std::size_t j = 0; j < opts.overrides.size(); ++j) {
          const auto index = opts.overrides[j].index;
          if (index < c.begin || index >= c.begin + c.rows)
            continue;
          Check(hipMemcpyAsync(F(x, (index - c.begin) * H()),
                               F(overrides, j * H()), H() * sizeof(float),
                               hipMemcpyDeviceToDevice, stream),
                "place Muse-Glimmer embedding override");
        }
      }
      std::size_t tap_index = 0;
      for (std::size_t l = 0; l < t.layers; ++l) {
        if (device && opts.taps.Wants(l)) {
          // The post-FFN residual is already in registers. Store directly
          // into the drafter's [row][tap][hidden] features.
          Layer(l, c, device + c.begin * stride + tap_index++ * H(), stride);
          continue;
        }
        Layer(l, c);
        if (!opts.taps.Wants(l))
          continue;
        auto& out = taps->layers[tap_index++].values;
        if (opts.taps.rows == TapRows::kAll)
          Tap(out.data() + c.begin * H(), 0, c.rows);
        else if (last_chunk)
          Tap(out.data(), c.rows - 1, 1);
      }
      const auto from = std::max(c.begin, keep_begin);
      const auto to = c.begin + c.rows;
      if (from < to) {
        auto timed = profiler.Time(S::kKeep);
        Check(hipMemcpyAsync(F(kept, (from - keep_begin) * H()),
                             F(x, (from - c.begin) * H()),
                             (to - from) * H() * sizeof(float),
                             hipMemcpyDeviceToDevice, stream),
              "keep Muse-Glimmer GGUF rows");
      }
    }
    fast_chunk = false;
    kept_first = length + keep_begin;
    kept_count = keep;
    length += n;
    append_rows = n;
    last_row = length - 1;
    rows_valid = true;
    if (profiled)
      ForwardEnd(profile_start, n);
  }

  // Diagnostic (package M6): decoder layer `l` alone on `input` (rows x
  // hidden FP32, positions 0..rows-1, the engine empty), the output rows back
  // to the host. Only layer l's K/V are written; the caller resets the engine
  // before any other use.
  std::vector<float> ReplayLayer(std::size_t l, std::span<const float> input,
                                 std::size_t rows) {
    if (length != 0)
      throw std::logic_error("Muse-Glimmer replay needs an empty engine");
    if (l >= t.layers || input.size() != rows * H())
      throw std::invalid_argument("Muse-Glimmer replay: bad layer or rows");
    std::vector<float> out(rows * H());
    for (const auto& c : plan::SplitAppend(0, rows, context)) {
      Check(hipMemcpy(F(x), input.data() + c.begin * H(),
                      c.rows * H() * sizeof(float), hipMemcpyHostToDevice),
            "upload Muse-Glimmer replay rows");
      Layer(l, c);
      Tap(out.data() + c.begin * H(), 0, c.rows);
    }
    rows_valid = false;
    logits_cached = false;
    return out;
  }

  void Truncate(std::size_t n) {
    if (n > length)
      throw std::invalid_argument("Muse-Glimmer truncate past the length");
    if (n == length)
      return;
    length = n;
    append_rows = 0;
    logits_cached = false;
    if (rows_valid && n > 0 && n - 1 >= kept_first &&
        n - 1 < kept_first + kept_count)
      last_row = n - 1;
    else
      rows_valid = false;
  }

  // Final norm (muse-glimmer.cpp:180) and head (:185) into head_out.
  void RawHead(const float* residual, std::size_t rows) {
    const auto& out = model->Get(GgufRole::kOutput);
    InputNorm(residual, model->Get(GgufRole::kOutputNorm).f32(), F(head_norm),
              rows, out.layout);
    if (options.emulate_q8k_activations)
      gguf_ops::Q8KRoundTrip(F(head_norm), F(head_norm), rows, H(), stream);
    if (options.w4a8) {
      int8_input.Project(out, F(head_out), stream);
    } else if (options.gemv_decode && rows == 1 &&
               !(uniform_q4 && options.narrow_rows))
      gguf_ops::Gemv(out.type, out.data, F(head_norm), F(head_out), out.rows,
                     out.cols, stream);
    else if (options.narrow_rows)  // M4: narrow verify head
      gguf_ops::KQuantMatmul(
          out.type, out.data, F(head_norm), F(head_out), out.rows, out.cols,
          rows,
          gguf_ops::MatmulRoute{options.gemv_decode, true, false, uniform_q4},
          stream);
    else
      gguf_ops::KQuantMatmul(out.type, out.data, F(head_norm), F(head_out),
                             out.rows, out.cols, plan::kHeadRows, false,
                             stream);
  }

  void Head(const float* residual, std::size_t rows) {
    RawHead(residual, rows);
    gguf_ops::Softcap(F(head_out), rows * t.vocab, t.logit_scale, t.softcap,
                      stream);
  }

  void ReadHead(float* destination, std::size_t rows) {
    Check(
        hipMemcpyAsync(destination, F(head_out), rows * t.vocab * sizeof(float),
                       hipMemcpyDeviceToHost, stream),
        "read Muse-Glimmer GGUF logits");
    Check(hipStreamSynchronize(stream), "wait for Muse-Glimmer GGUF logits");
  }

  std::vector<float> LastLogits() {
    if (!rows_valid)
      throw std::logic_error(
          "Muse-Glimmer logits are not available: append first");
    if (!logits_cached) {
      auto timed = profiler.Time(S::kHead);
      last_logits.resize(t.vocab);
      Stage(ProfileStage::kTargetHead, 1, [&] {
        Head(F(kept, (last_row - kept_first) * H()), 1);
        ReadHead(last_logits.data(), 1);
      });
      logits_cached = true;
    }
    return last_logits;
  }

  // Verify a full proposal block without copying a rows x vocab array to
  // the sampler. Use exactly the same head (including softcap) as AllLogits.
  bool TryArgmaxRows(std::span<std::int32_t> predictions,
                     std::size_t valid_vocab) {
    if (!rows_valid || !append_rows || kept_count != append_rows ||
        kept_count != predictions.size() || kept_count > plan::kHeadRows)
      return false;
    auto timed = profiler.Time(S::kHead);
    Stage(ProfileStage::kTargetHead, kept_count, [&] {
      RawHead(F(kept), kept_count);
      const auto width = valid_vocab ? std::min(valid_vocab, t.vocab) : t.vocab;
      // The normalized rows are no longer needed after projection.
      gguf_ops::SoftcapArgmaxRows(
          F(head_out), kept_count, t.vocab, width, t.logit_scale, t.softcap,
          head_norm.data(), head_norm.size(),
          static_cast<std::int32_t*>(head_ids.data()), stream);
      Check(hipMemcpyAsync(predictions.data(), head_ids.data(),
                           predictions.size_bytes(), hipMemcpyDeviceToHost,
                           stream),
            "read Muse-Glimmer verification IDs");
      Check(hipStreamSynchronize(stream), "wait for Muse-Glimmer verification");
    });
    return true;
  }

  std::vector<float> AllLogits() {
    if (!rows_valid || !append_rows)
      throw std::logic_error(
          "Muse-Glimmer logits are not available: append first");
    if (kept_count != append_rows)
      throw std::logic_error(
          "Muse-Glimmer GGUF AllLogits: the last append had more than 64 "
          "rows; open the engine with keep_all_rows");
    auto timed = profiler.Time(S::kHead);
    std::vector<float> result(kept_count * t.vocab);
    Stage(ProfileStage::kTargetHead, kept_count, [&] {
      for (std::size_t first = 0; first < kept_count;
           first += plan::kHeadRows) {
        const auto rows = std::min(plan::kHeadRows, kept_count - first);
        Head(F(kept, first * H()), rows);
        ReadHead(result.data() + first * t.vocab, rows);
      }
    });
    return result;
  }

  std::vector<std::vector<TopEntry>> HeadReadout(std::span<const float> rows,
                                                 std::size_t count,
                                                 std::size_t top) {
    if (rows.size() != count * H())
      throw std::invalid_argument(
          "Muse-Glimmer readout rows have the wrong size");
    if (!top || top > t.vocab)
      throw std::invalid_argument("Muse-Glimmer readout k out of range");
    auto timed = profiler.Time(S::kHead);
    std::vector<std::vector<TopEntry>> result;
    result.reserve(count);
    std::vector<float> probabilities(plan::kHeadRows * t.vocab);
    for (std::size_t first = 0; first < count; first += plan::kHeadRows) {
      const auto n = std::min(plan::kHeadRows, count - first);
      Check(hipMemcpy(head_in.data(), rows.data() + first * H(),
                      n * H() * sizeof(float), hipMemcpyHostToDevice),
            "upload Muse-Glimmer readout rows");
      Head(F(head_in), n);
      gguf_ops::SoftmaxRows(F(head_out), n, t.vocab, stream);
      ReadHead(probabilities.data(), n);
      for (std::size_t r = 0; r < n; ++r)
        result.push_back(TopLowest(
            std::span<const float>(probabilities.data() + r * t.vocab, t.vocab),
            top));
    }
    return result;
  }

  std::vector<float> EmbedRows(std::span<const TokenId> tokens, bool normed) {
    CheckIds(tokens);
    std::vector<float> result(tokens.size() * H());
    if (tokens.empty())
      return result;
    Stage(ProfileStage::kDraftEmbed, tokens.size(),
          [&] { EmbedInto(tokens, normed, result); });
    return result;
  }

  void EmbedInto(std::span<const TokenId> tokens, bool normed,
                 std::vector<float>& result) {
    UploadIds(tokens);
    const auto& e = model->Get(GgufRole::kTokenEmbd);
    for (std::size_t first = 0; first < tokens.size();
         first += plan::kChunkRows) {
      const auto n = std::min(plan::kChunkRows, tokens.size() - first);
      if (normed)
        Embed(first, n, F(norm));
      else
        gguf_ops::GatherRows(
            e.type, e.data, e.row_bytes,
            static_cast<const std::uint32_t*>(ids.data()) + first, F(norm), n,
            H(), stream);
      Check(hipMemcpyAsync(result.data() + first * H(), F(norm),
                           n * H() * sizeof(float), hipMemcpyDeviceToHost,
                           stream),
            "read Muse-Glimmer GGUF embedding rows");
      Check(hipStreamSynchronize(stream),
            "wait for Muse-Glimmer GGUF embedding rows");
    }
  }

  // output.weight only (muse-glimmer.cpp:185): no final norm, no logit scale
  // and no soft-cap (both monotonic); lowest id on ties.
  std::vector<TokenId> HeadArgmax(std::span<const float> rows,
                                  std::size_t count) {
    if (rows.size() != count * H())
      throw std::invalid_argument(
          "Muse-Glimmer HeadArgmax rows have the wrong size");
    auto timed = profiler.Time(S::kHead);
    const auto& out = model->Get(GgufRole::kOutput);
    std::vector<TokenId> result(count);
    Stage(ProfileStage::kDraftHead, count, [&] {
      for (std::size_t first = 0; first < count; first += plan::kHeadRows) {
        const auto n = std::min(plan::kHeadRows, count - first);
        Check(hipMemcpy(head_norm.data(), rows.data() + first * H(),
                        n * H() * sizeof(float), hipMemcpyHostToDevice),
              "upload Muse-Glimmer HeadArgmax rows");
        if (options.narrow_rows)  // M4: GEMV or narrow head
          gguf_ops::KQuantMatmul(
              out.type, out.data, F(head_norm), F(head_out), out.rows, out.cols,
              n, gguf_ops::MatmulRoute{true, true, false, uniform_q4}, stream);
        else
          gguf_ops::KQuantMatmul(out.type, out.data, F(head_norm), F(head_out),
                                 out.rows, out.cols, plan::kHeadRows, false,
                                 stream);
        gguf_ops::ArgmaxRows(F(head_out), n, t.vocab, t.vocab,
                             static_cast<std::int32_t*>(head_ids.data()),
                             stream);
        Check(hipMemcpyAsync(result.data() + first, head_ids.data(), n * 4,
                             hipMemcpyDeviceToHost, stream),
              "read Muse-Glimmer HeadArgmax ids");
        Check(hipStreamSynchronize(stream), "wait for Muse-Glimmer HeadArgmax");
      }
    });
    return result;
  }
};

GgufEngine::GgufEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GgufEngine::~GgufEngine() = default;

std::unique_ptr<GgufEngine> GgufEngine::Open(const GgufFiles& files,
                                             const GgufEngineOptions& options) {
  return std::unique_ptr<GgufEngine>(
      new GgufEngine(std::make_unique<Impl>(files, options)));
}

void GgufEngine::Reset() {
  impl_->length = 0;
  impl_->append_rows = 0;
  impl_->rows_valid = false;
  impl_->logits_cached = false;
}
void GgufEngine::Append(std::span<const std::int32_t> ids,
                        const AppendOptions& options, TapOutput* taps) {
  if (!taps || !taps->device.data)
    return impl_->Append(ids, options, taps);
  // The drafter reuses this buffer on its own stream. Release it once
  // per verification block, including when a later layer fails to launch.
  try {
    impl_->Append(ids, options, taps);
  } catch (...) {
    (void)hipStreamSynchronize(impl_->stream);
    throw;
  }
  Synchronize();
}
void GgufEngine::Truncate(std::size_t n) {
  impl_->Truncate(n);
}
std::vector<float> GgufEngine::ReplayLayer(std::size_t layer,
                                           std::span<const float> input,
                                           std::size_t rows) {
  return impl_->ReplayLayer(layer, input, rows);
}
std::vector<float> GgufEngine::LastLogits() {
  return impl_->LastLogits();
}
std::vector<float> GgufEngine::AllLogits() {
  return impl_->AllLogits();
}
bool GgufEngine::TryArgmaxRows(std::span<std::int32_t> predictions,
                               std::size_t valid_vocab) {
  return impl_->TryArgmaxRows(predictions, valid_vocab);
}
std::vector<std::vector<TopEntry>> GgufEngine::HeadReadout(
    std::span<const float> rows, std::size_t count, std::size_t k) {
  return impl_->HeadReadout(rows, count, k);
}
std::size_t GgufEngine::Sequences() const {
  return impl_->stash.size();
}
void GgufEngine::BindSequence(std::size_t i) {
  impl_->BindSequence(i);
}
void GgufEngine::CopySequence(std::size_t from, std::size_t to,
                              std::size_t n) {
  impl_->CopySequence(from, to, n);
}
std::size_t GgufEngine::ContextLimit() const {
  return impl_->context;
}
std::size_t GgufEngine::Length() const {
  return impl_->length;
}
std::vector<float> GgufEngine::EmbedRows(std::span<const TokenId> ids) {
  return impl_->EmbedRows(ids, true);
}

std::vector<float> GgufEngine::RawEmbedRows(std::span<const TokenId> ids) {
  return impl_->EmbedRows(ids, false);
}
bool GgufEngine::HasUniformQ4() const {
  return impl_->uniform_q4;
}
const GgufDeviceTensor& GgufEngine::DraftEmbedding() const {
  return impl_->model->Get(GgufRole::kTokenEmbd);
}
const GgufDeviceTensor& GgufEngine::DraftHead() const {
  return impl_->model->Get(GgufRole::kOutput);
}
std::vector<TokenId> GgufEngine::HeadArgmax(std::span<const float> normed_rows,
                                            std::size_t n_rows) {
  return impl_->HeadArgmax(normed_rows, n_rows);
}
const GgufTextConfig& GgufEngine::config() const {
  return impl_->t;
}
const GgufEngineOptions& GgufEngine::options() const {
  return impl_->options;
}
const GgufLoadReport& GgufEngine::load_report() const {
  return impl_->report;
}
void GgufEngine::Synchronize() {
  Check(hipStreamSynchronize(impl_->stream),
        "wait for Muse-Glimmer GGUF stream");
}
void GgufEngine::SetNarrowRows(bool on) {
  impl_->options.narrow_rows = on;
}
GgufProfile GgufEngine::Profile() {
  return impl_->profiler.Read();
}
void GgufEngine::ResetProfile() {
  impl_->profiler.Reset();
}

std::unique_ptr<Engine> CreateGgufEngine(const GgufFiles& files,
                                         std::uint32_t context,
                                         std::string* error) {
  return CreateGgufEngine(files, context, PrefillRoute::kExact, error);
}

std::unique_ptr<Engine> CreateGgufEngine(
    const GgufFiles& files, std::uint32_t context, PrefillRoute prefill,
    std::string* error, std::uint64_t* fast_bytes, GgufPrecision precision) {
  try {
    GgufEngineOptions options;
    options.context = context ? context : gguf_plan::kDefaultContext;
    options.prefill = prefill;
    options.w4a8 = precision.w4a8;
    options.q4_kv = precision.q4_kv;
    options.sequences = precision.sequences;
    // The device memory claim goes to the server log before any allocation.
    options.log = [](std::string_view line) {
      std::fprintf(stderr, "%.*s\n", static_cast<int>(line.size()),
                   line.data());
    };
    auto engine = GgufEngine::Open(files, options);
    if (fast_bytes)
      *fast_bytes = engine->load_report().claim.fast_prefill;
    return engine;
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
  } catch (...) {
    if (error)
      *error = "Muse-Glimmer GGUF engine: unknown failure";
  }
  return nullptr;
}

}  // namespace muse_glimmer
