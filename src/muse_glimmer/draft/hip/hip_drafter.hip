// The device DFlash drafter. Own work (MIT). The original graph follows
// llama.cpp b11719 (docs/MODEL-CONTRACTS.md, "DFlash drafter", items cited
// below as [n]); its CPU transcription is draft/dflash_reference.cpp (test
// only). The 1.5 additions are described in docs/DFLASH2.md. The structure
// follows this repository's GGUF engine (gguf/hip/gguf_engine_hip.hip: Impl,
// the memory claim before allocation, whole groups of sixteen rows per
// projection); Gufo v0.41.0's src/models/qwen/hip/dflash.hpp and
// families/qwen/kernels/dflash_kernels.hip were read for the split into a
// context pass and a block pass, nothing was copied from them.
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "muse_glimmer/draft/hip/draft_ops.hpp"
#include "muse_glimmer/draft/hip/hip_drafter.hpp"
#include "muse_glimmer/draft/verification.hpp"
#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/hip/gguf_device_model.hpp"
#include "muse_glimmer/gguf/hip/gguf_engine_hip.hpp"
#include "muse_glimmer/gguf/hip/gguf_ops.hpp"
#include "muse_glimmer/gguf/hip/w4a8.hpp"
#include "muse_glimmer/hip/native_ops.hpp"

namespace muse_glimmer {
namespace {
using native::Check;
namespace plan = draft_plan;

float* F(native::DeviceBuffer& buffer, std::size_t offset_floats = 0) {
  return static_cast<float*>(buffer.data()) + offset_floats;
}

void Zero(native::DeviceBuffer& buffer) {
  if (buffer.size())
    Check(hipMemset(buffer.data(), 0, buffer.size()),
          "clear Muse-Glimmer DFlash scratch");
}

// One tensor on the device, as stored.
struct DeviceTensor {
  native::DeviceBuffer buffer;
  QuantType type = QuantType::kF32;
  std::size_t in = 0;   // contraction width (GGUF ne[0])
  std::size_t out = 1;  // output rows (GGUF ne[1])
  const float* f32() const { return static_cast<const float*>(buffer.data()); }
};

struct Convolution {
  native::DeviceBuffer base, projection;
};

struct DeviceBlock {
  Convolution attn_conv, ffn_conv;
  DeviceTensor attn_norm, attn_q, attn_k, attn_v, attn_output;
  DeviceTensor attn_q_norm, attn_k_norm;
  DeviceTensor ffn_norm, ffn_gate, ffn_up, ffn_down;
};

QuantType ToQuant(gufo::core::GgmlType type) {
  const auto code = static_cast<std::uint32_t>(type);
  if (!IsAcceptedType(code))
    throw std::invalid_argument("Muse-Glimmer DFlash drafter: tensor type " +
                                std::to_string(code) +
                                " is not one the device kernels take");
  return static_cast<QuantType>(code);
}

}  // namespace

struct HipDrafter::Impl {
  HipDrafterOptions options;
  DflashConfig c;
  HipDrafterReport report;
  std::size_t context = 0;
  std::size_t capacity = 0;  // cache rows: context + block size
  float scale = 0.F;
  hipStream_t stream = nullptr;

  DeviceTensor fc, enc_norm, output_norm;
  bool uniform_q4 = false;
  bool confidence = false;
  native::DeviceBuffer predecessor, successor, selector_hidden, draft_logits;
  std::vector<DeviceBlock> blocks;
  std::vector<native::DeviceBuffer> keys, values;  // per layer [capacity][kv]
  native::DeviceBuffer cos_table, sin_table;
  // Context chunk: features, fused, normed, k, v. Block pass: x (= fused),
  // norm (= normed), branch, q, attention, k, v, gate, up.
  native::DeviceBuffer features, fused, normed, k, v, branch, q, attention,
      gate, up;
  std::size_t length = 0;
  std::vector<float> last_hidden;
  std::size_t hidden_rows = 0;

  // The other sequences' caches, context lengths and held device taps
  // (features), swapped in by BindSequence as in GgufEngine. The block
  // pass's hidden rows are scratch: binding forgets them.
  struct Sequence {
    std::vector<native::DeviceBuffer> keys, values;
    native::DeviceBuffer features;
    std::size_t length = 0;
  };
  std::vector<Sequence> stash;
  std::size_t bound = 0;

  void Swap(Sequence& s) {
    using std::swap;
    swap(keys, s.keys);
    swap(values, s.values);
    swap(features, s.features);
    swap(length, s.length);
  }
  void BindSequence(std::size_t i) {
    if (i >= stash.size())
      throw std::out_of_range("Muse-Glimmer DFlash drafter: no sequence " +
                              std::to_string(i));
    if (i == bound)
      return;
    Swap(stash[bound]);
    Swap(stash[i]);
    bound = i;
    last_hidden.clear();
    hidden_rows = 0;
  }
  // As GgufEngine's: tiles of 16 keys and row-major values, so the rows up
  // to whole tiles covering n.
  void CopySequence(std::size_t from, std::size_t to, std::size_t n) {
    if (from >= stash.size() || to >= stash.size() || from == to)
      throw std::out_of_range("Muse-Glimmer DFlash drafter: bad sequence copy");
    auto& source = from == bound ? keys : stash[from].keys;
    auto& source_v = from == bound ? values : stash[from].values;
    auto& target = to == bound ? keys : stash[to].keys;
    auto& target_v = to == bound ? values : stash[to].values;
    if (n > (from == bound ? length : stash[from].length))
      throw std::invalid_argument("DFlash: copy past the context length");
    const std::size_t tile = gguf_ops::kDraftKeyTile;
    const auto rows = (n + tile - 1) / tile * tile;
    const std::size_t bytes = KW() * (options.kv_fp32 ? 4 : 2);
    for (std::size_t l = 0; l < keys.size(); ++l) {
      const auto count = std::min(rows * bytes, source[l].size());
      Check(hipMemcpyAsync(target[l].data(), source[l].data(), count,
                           hipMemcpyDeviceToDevice, stream),
            "copy Muse-Glimmer DFlash sequence keys");
      Check(hipMemcpyAsync(target_v[l].data(), source_v[l].data(), count,
                           hipMemcpyDeviceToDevice, stream),
            "copy Muse-Glimmer DFlash sequence values");
    }
    (to == bound ? length : stash[to].length) = n;
  }
  void AllocateSequences() {
    stash.resize(options.sequences);
    for (std::size_t i = 1; i < stash.size(); ++i) {
      auto& s = stash[i];
      s.keys.resize(keys.size());
      s.values.resize(values.size());
      for (std::size_t l = 0; l < keys.size(); ++l) {
        s.keys[l].Resize(keys[l].size());
        s.values[l].Resize(values[l].size());
        Zero(s.keys[l]);
        Zero(s.values[l]);
      }
      s.features.Resize(features.size());
      Zero(s.features);
    }
  }

  std::size_t H() const { return c.hidden; }
  std::size_t QW() const { return c.q_width(); }
  std::size_t KW() const { return c.kv_width(); }
  std::size_t FW() const { return c.feature_width(); }
  bool TiledKeys() const {
    return c.head_dim == 128 && c.heads == 32 && c.kv_heads == 8 &&
           !options.kv_fp32 && capacity % gguf_ops::kDraftKeyTile == 0;
  }

  void Log(const std::string& message) const {
    if (options.log)
      options.log(message);
  }

  Impl(const DflashFiles& files, HipDrafterOptions settings)
      : options(std::move(settings)), c(files.config()) {
    context = options.context ? options.context : gguf_plan::kDefaultContext;
    if (context > gguf_plan::kMaxContext)
      throw std::invalid_argument(
          "Muse-Glimmer DFlash drafter context must be 1.." +
          std::to_string(gguf_plan::kMaxContext));
    if (c.block_size < 2 || c.block_size > plan::kBlockRows)
      throw std::invalid_argument(
          "Muse-Glimmer DFlash drafter: block size must be 2..16");
    if (c.head_dim < 64 || c.head_dim > 256 || c.head_dim % 32 || !c.kv_heads ||
        c.heads % c.kv_heads || c.hidden % 16 || c.ffn % 16 ||
        c.target_layers.empty() || c.blocks == 0)
      throw std::invalid_argument(
          "Muse-Glimmer DFlash drafter: unsupported dimensions");
    if (c.sliding_window && c.sliding_window < c.block_size)
      throw std::invalid_argument(
          "Muse-Glimmer DFlash drafter: window shorter than the block");
    capacity = context + c.block_size;
    scale = 1.0F / std::sqrt(static_cast<float>(c.head_dim));  // [5]
    if (options.sequences < 1)
      throw std::invalid_argument(
          "Muse-Glimmer DFlash drafter: at least one sequence");
    report.claim =
        plan::PlanMemory(c, files.tensor_bytes(), context, options.kv_fp32);
    // Every sequence has its own K/V and feature rows.
    report.claim.kv_cache *= options.sequences;
    report.claim.activations +=
        (options.sequences - 1) * plan::kChunkRows * c.feature_width() * 4;
    Log(plan::DescribeMemory(report.claim, context, options.kv_fp32));
    Check(hipMemGetInfo(&report.device_free_before, &report.device_total),
          "query Muse-Glimmer device memory");
    Log("Muse-Glimmer DFlash drafter: device reports " +
        std::to_string(report.device_free_before) + " free of " +
        std::to_string(report.device_total) + " bytes before loading");
    Check(hipStreamCreate(&stream), "create Muse-Glimmer DFlash stream");
    try {
      Load(files);
      const std::size_t element = options.kv_fp32 ? 4 : 2;
      keys.resize(c.blocks);
      values.resize(c.blocks);
      for (std::size_t l = 0; l < c.blocks; ++l) {
        keys[l].Resize(capacity * KW() * element);
        values[l].Resize(capacity * KW() * element);
        Zero(keys[l]);
        Zero(values[l]);
      }
      std::vector<float> cosines, sines;
      gguf_plan::RopeTables(c.rope_base, c.head_dim, capacity, cosines, sines);
      cos_table.Upload(std::as_bytes(std::span(cosines)));
      sin_table.Upload(std::as_bytes(std::span(sines)));
      Reserve();
      AllocateSequences();
      Check(hipMemGetInfo(&report.device_free_after, &report.device_total),
            "query Muse-Glimmer device memory");
      Log("Muse-Glimmer DFlash drafter: device reports " +
          std::to_string(report.device_free_after) +
          " bytes free after weights, K/V and scratch");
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

  // Every tensor allocated first, then uploaded as stored (K-quant blocks
  // unchanged, F32 norms) through the SDK's WeightUpload from the drafter
  // file's own mapping.
  void Load(const DflashFiles& files) {
    std::vector<std::pair<native::DeviceBuffer*, const DflashTensor*>> all;
    std::vector<GgufDeviceTensor> matrices;
    const auto upload_buffer = [&](native::DeviceBuffer& buffer,
                                   const DflashTensor& source) {
      buffer.Resize(source.bytes);
      report.resident_weight_bytes += source.bytes;
      all.emplace_back(&buffer, &source);
    };
    const auto add = [&](DeviceTensor& target, const DflashTensor& source) {
      target.type = ToQuant(source.type);
      target.in = static_cast<std::size_t>(source.in);
      target.out = static_cast<std::size_t>(source.out);
      if (target.type != QuantType::kF32 &&
          RowBytes(target.type, target.in) * target.out != source.bytes)
        throw std::invalid_argument(
            "Muse-Glimmer DFlash drafter: tensor byte size mismatch");
      upload_buffer(target.buffer, source);
      if (c.dflash2 && target.type != QuantType::kF32)
        matrices.push_back({target.buffer.data(), target.type, target.in,
                            target.out, RowBytes(target.type, target.in)});
    };
    if (c.dflash2) {
      upload_buffer(predecessor, files.predecessor());
      upload_buffer(successor, files.successor());
      upload_buffer(selector_hidden, files.selector_hidden());
    }
    add(fc, files.fc());
    add(enc_norm, files.enc_output_norm());
    add(output_norm, files.output_norm());
    blocks.resize(files.blocks().size());
    for (std::size_t b = 0; b < blocks.size(); ++b) {
      const auto& s = files.blocks()[b];
      auto& d = blocks[b];
      if (c.dflash2) {
        upload_buffer(d.attn_conv.base, s.attn_conv_base);
        upload_buffer(d.attn_conv.projection, s.attn_conv_proj);
        upload_buffer(d.ffn_conv.base, s.ffn_conv_base);
        upload_buffer(d.ffn_conv.projection, s.ffn_conv_proj);
      }
      add(d.attn_norm, s.attn_norm);
      add(d.attn_q, s.attn_q);
      add(d.attn_k, s.attn_k);
      add(d.attn_v, s.attn_v);
      add(d.attn_output, s.attn_output);
      add(d.attn_q_norm, s.attn_q_norm);
      add(d.attn_k_norm, s.attn_k_norm);
      add(d.ffn_norm, s.ffn_norm);
      add(d.ffn_gate, s.ffn_gate);
      add(d.ffn_up, s.ffn_up);
      add(d.ffn_down, s.ffn_down);
    }
    if (fc.in != FW() || fc.out != H() || fc.type == QuantType::kF32)
      throw std::invalid_argument(
          "Muse-Glimmer DFlash drafter: fc is not [features x hidden] blocks");
    Log("Muse-Glimmer DFlash drafter: allocated " +
        std::to_string(report.resident_weight_bytes) + " device bytes for " +
        std::to_string(all.size()) + " tensors as stored; uploading");
    const auto begin = std::chrono::steady_clock::now();
    std::string error;
    auto upload =
        gufo::hip::WeightUpload::Create(files.mapped_regions(), &error);
    if (!upload)
      throw std::runtime_error("Muse-Glimmer DFlash weight upload: " + error);
    try {
      for (const auto& [target, source] : all)
        if (!upload->CopyMapped(source->data, source->bytes, target->data(),
                                &error))
          throw std::runtime_error("Muse-Glimmer DFlash weight upload: " +
                                   error);
      if (!upload->Finish(&error))
        throw std::runtime_error("Muse-Glimmer DFlash weight upload: " + error);
    } catch (...) {
      // Queued copies still write into this object's buffers.
      std::string ignored;
      (void)upload->Finish(&ignored);
      throw;
    }
    // Verify every packed group on this drafter independently of the
    // target. This changes only the Q4 decoder, never activation precision.
    uniform_q4 = c.dflash2 && matrices.size() == 1 + 7 * c.blocks &&
                 w4a8::HasUniformGroups(matrices, stream);
    if (uniform_q4)
      Log("Muse-Glimmer DFlash-2: verified uniform Q4_K groups");
    report.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
            .count();
    Log("Muse-Glimmer DFlash drafter: uploaded " +
        std::to_string(report.resident_weight_bytes) + " weight bytes in " +
        std::to_string(report.load_seconds) + " s");
  }

  void Reserve() {
    const auto f = sizeof(float);
    const auto chunk = plan::kChunkRows;
    const auto block = plan::kBlockRows;
    features.Resize(chunk * FW() * f);
    if (c.dflash2) {
      // The context pass and block pass do not overlap. During a block
      // features holds the convolution output then both sets of coefficients.
      // During selection the same space holds tile winners and the result.
      if (chunk * FW() <
          block * std::max<std::size_t>(H() + c.dynamic_width(),
                                        draft_ops::kSelectorScratch + 1))
        throw std::invalid_argument("insufficient DFlash-2 scratch");
      draft_logits.Resize(block * c.kVocab * f);
    }
    fused.Resize(chunk * H() * f);
    normed.Resize(chunk * H() * f);
    k.Resize(chunk * KW() * f);
    v.Resize(chunk * KW() * f);
    branch.Resize(block * H() * f);
    q.Resize(block * QW() * f);
    attention.Resize(block * QW() * f);
    gate.Resize(block * c.ffn * f);
    up.Resize(block * c.ffn * f);
    // Padding rows of a group of sixteen are computed and ignored; clearing
    // once keeps them finite.
    for (auto* buffer : {&features, &fused, &normed, &k, &v, &branch, &q,
                         &attention, &gate, &up})
      Zero(*buffer);
  }

  void Project(const DeviceTensor& w, const float* in, float* out,
               std::size_t rows) {
    if (options.narrow_rows)  // M4: GEMV or gguf_plan::LaunchWidth
      gguf_ops::KQuantMatmul(
          w.type, w.buffer.data(), in, out, w.out, w.in, rows,
          gguf_ops::MatmulRoute{true, true, false, uniform_q4}, stream);
    else
      gguf_ops::KQuantMatmul(w.type, w.buffer.data(), in, out, w.out, w.in,
                             gguf_plan::PaddedRows(rows), false, stream);
  }

  // M4: the round profile (HipDrafterOptions::profile).
  template<class F>
  void Stage(ProfileStage stage, std::size_t rows, const F& body) {
    ProfiledStage(
        options.profile, stage, rows,
        [this] {
          Check(hipStreamSynchronize(stream),
                "wait for Muse-Glimmer DFlash stream");
        },
        body);
  }

  // Per-head K norm and NEOX RoPE of `rows` keys at positions start.., then
  // K and V into layer l's cache.
  void StoreKv(std::size_t l, std::size_t rows, std::size_t start) {
    const auto& b = blocks[l];
    gguf_ops::HeadRmsNorm(F(k), b.attn_k_norm.f32(), rows, c.kv_heads,
                          c.head_dim, KW(), c.rms_eps, stream);
    draft_ops::RopeNeox(F(k), rows, c.kv_heads, c.head_dim, KW(), start,
                        F(cos_table), F(sin_table), stream);
    gguf_ops::WriteKv(F(k), F(v), keys[l].data(), values[l].data(), rows, KW(),
                      start, options.kv_fp32, stream, TiledKeys());
  }

  // [2], [3]: fc, enc.output_norm, then per layer K = wk g (k norm, RoPE at
  // the target position), V = wv g (no norm), into the cache.
  // A null host pointer means the target wrote one block straight into
  // features. The kept rows are a prefix, in the same layout as the upload.
  void AppendContext(const float* host, std::size_t rows, std::uint32_t first) {
    if (first != length)
      throw std::invalid_argument(
          "DFlash AppendContext: first_position " + std::to_string(first) +
          " is not the context length " + std::to_string(length));
    if (!host && rows > plan::kChunkRows)
      throw std::invalid_argument("DFlash device taps exceed feature scratch");
    if (rows > context - length)
      throw std::length_error("DFlash AppendContext: context limit");
    Stage(ProfileStage::kContextAppend, rows,
          [&] { AppendChunks(host, rows); });
    length += rows;
  }

  void AppendChunks(const float* host, std::size_t rows) {
    for (std::size_t at = 0; at < rows; at += plan::kChunkRows) {
      const auto n = std::min(plan::kChunkRows, rows - at);
      if (host)
        Check(hipMemcpyAsync(features.data(), host + at * FW(),
                             n * FW() * sizeof(float), hipMemcpyHostToDevice,
                             stream),
              "upload Muse-Glimmer DFlash features");
      Project(fc, F(features), F(fused), n);
      gguf_ops::RmsNorm(F(fused), enc_norm.f32(), F(normed), n, H(), c.rms_eps,
                        stream);
      for (std::size_t l = 0; l < c.blocks; ++l) {
        Project(blocks[l].attn_k, F(normed), F(k), n);
        Project(blocks[l].attn_v, F(normed), F(v), n);
        StoreKv(l, n, length + at);
      }
      // The host rows and the features buffer are reused: wait per chunk.
      Check(hipStreamSynchronize(stream),
            "wait for Muse-Glimmer DFlash context");
    }
  }

  void Truncate(std::uint32_t n) {
    if (n > length)
      throw std::invalid_argument("DFlash Truncate beyond the context length");
    length = n;
  }

  std::vector<float> BlockInput(std::span<const TokenId> ids, DraftHost& host) {
    if (options.embedding == DraftEmbedding::kRaw)
      if (auto* engine = dynamic_cast<GgufEngine*>(&host))
        return engine->RawEmbedRows(ids);  // [4], dflash.cpp:947
    return host.EmbedRows(ids);
  }

  // [4] to [7]: the block [anchor, mask * n] at positions position..position
  // + n, five layers non-causal over the windowed context and the block,
  // output_norm, the target's head.
  std::vector<TokenId> Propose(TokenId anchor, std::uint32_t position,
                               std::uint32_t n, DraftHost& host) {
    if (n == 0 || n + 1 > c.block_size)
      throw std::invalid_argument(
          "DFlash Propose: n must be in [1, block_size - 1]");
    if (position != length)
      throw std::invalid_argument(
          "DFlash Propose: the context holds " + std::to_string(length) +
          " positions, expected " + std::to_string(position));
    const std::size_t rows = std::size_t{n} + 1;
    auto* engine = dynamic_cast<GgufEngine*>(&host);
    std::vector<float> input;
    if (c.dflash2 && engine && options.embedding == DraftEmbedding::kRaw) {
      // The target table is immutable. Write the residual directly on the
      // stream that runs the draft layers, with no transfer or stream wait.
      const auto& table = engine->DraftEmbedding();
      if (table.cols != H())
        throw std::invalid_argument("DFlash-2 embedding width mismatch");
      Stage(ProfileStage::kDraftEmbed, rows, [&] {
        gguf_ops::GatherDraftRows(table, static_cast<std::uint32_t>(anchor),
                                  c.mask_token_id, F(fused), rows, stream);
      });
    } else {
      std::vector<TokenId> ids(rows, static_cast<TokenId>(c.mask_token_id));
      ids[0] = anchor;
      input = BlockInput(ids, host);
      if (input.size() != rows * H())
        throw std::runtime_error(
            "DFlash Propose: EmbedRows returned the wrong size");
    }
    const auto forward = [&] {
      Stage(ProfileStage::kDraftForward, rows,
            [&] { BlockPass(input, position, n); });
    };
    if (c.dflash2) {
      if (!engine || anchor < 0 || std::size_t(anchor) >= c.kVocab)
        throw std::invalid_argument(
            "DFlash-2 needs a GGUF target and a valid anchor");
      const auto& head = engine->DraftHead();
      if (head.cols != H() || head.rows != c.kVocab)
        throw std::invalid_argument("DFlash-2 target head shape mismatch");
      std::vector<TokenId> ids_out(n);
      hidden_rows = 0;
      forward();
      Stage(ProfileStage::kDraftHead, n, [&] {
        // Up to three proposals always share one four-row launch.
        const bool choose = confidence && n > 3;
        Select(head, engine->HasUniformQ4(), anchor, ids_out, choose);
        if (choose)
          ids_out.resize(
              draft_verify::UnpackAndChoose(ids_out, engine->options().w4a8));
      });
      hidden_rows = n;
      return ids_out;
    }
    forward();
    auto proposals = host.HeadArgmax(last_hidden, n);
    if (proposals.size() != n)
      throw std::runtime_error(
          "DFlash Propose: HeadArgmax returned the wrong size");
    return proposals;
  }

  // DFlash-2 uses the target's output matrix directly. Its own GGUF
  // specifies neither logit scaling nor soft-capping. The selector adds a
  // transition score to each of the top 16 unmodified logits.
  void Select(const GgufDeviceTensor& head, bool uniform_head, TokenId anchor,
              std::span<TokenId> result, bool choose) {
    const auto n = static_cast<unsigned>(result.size());
    if (options.narrow_rows)
      gguf_ops::KQuantMatmul(
          head.type, head.data, F(branch), F(draft_logits), head.rows,
          head.cols, n, gguf_ops::MatmulRoute{true, true, false, uniform_head},
          stream);
    else
      gguf_ops::KQuantMatmul(head.type, head.data, F(branch), F(draft_logits),
                             head.rows, head.cols, plan::kBlockRows, false,
                             stream);
    ExtraProjection(selector_hidden, F(branch), F(normed), n, c.kRank);
    auto* ids = static_cast<int*>(features.data());
    draft_ops::Select(F(draft_logits), F(normed), predecessor.data(),
                      successor.data(), anchor, n, ids + n, ids, stream,
                      fc.type == QuantType::kQ8_0, choose);
    Check(hipMemcpyAsync(result.data(), ids, result.size_bytes(),
                         hipMemcpyDeviceToHost, stream),
          "read DFlash-2 tokens");
    Check(hipStreamSynchronize(stream), "wait for DFlash-2 selector");
    for (const auto id : result)
      if (id < 0)
        throw std::runtime_error(
            "DFlash-2 selector: nonfinite candidate score");
  }

  // The binder requires Q8_0 throughout the Q8_0 graph. Both output
  // workspaces hold a full sixteen rows, including any padded lanes.
  void ExtraProjection(const native::DeviceBuffer& weights, const float* input,
                       float* out, unsigned rows, unsigned width) {
    if (fc.type == QuantType::kQ8_0)
      gguf_ops::KQuantMatmul(
          QuantType::kQ8_0, weights.data(), input, out, width, c.hidden, rows,
          gguf_ops::MatmulRoute{false, options.narrow_rows, false}, stream);
    else
      draft_ops::Bf16Projection(weights.data(), input, out, rows, c.hidden,
                                width, stream);
  }

  // Side 0 acts on the normalized sublayer input. Side 1 acts on its
  // projected output using coefficients computed once on side 0.
  float* Convolve(const Convolution& conv, float* input, unsigned side,
                  unsigned rows) {
    if (!c.dflash2)
      return input;
    float* coeff = F(features, plan::kBlockRows * H());
    if (side == 0)
      ExtraProjection(conv.projection, input, coeff, rows, c.dynamic_width());
    draft_ops::DynamicConv(input, static_cast<const float*>(conv.base.data()),
                           coeff, F(features), rows, c.hidden, side, stream);
    return F(features);
  }

  // The device half of Propose: the block's layers and output_norm; the
  // original DFlash needs host rows for HeadArgmax. DFlash-2's selector
  // reads its rows on the same stream and waits only for the selected IDs.
  void BlockPass(const std::vector<float>& input, std::uint32_t position,
                 std::uint32_t n) {
    const std::size_t rows = std::size_t{n} + 1;
    // The residual lives in `fused` and the normed rows in `normed`: the
    // context pass is not running (one stream, one caller).
    // The DFlash-2 device gather has already filled the input residual.
    if (!input.empty())
      Check(
          hipMemcpyAsync(fused.data(), input.data(), rows * H() * sizeof(float),
                         hipMemcpyHostToDevice, stream),
          "upload Muse-Glimmer DFlash block rows");
    const std::size_t last_key = position + n;
    for (std::size_t l = 0; l < c.blocks; ++l) {
      const auto& b = blocks[l];
      // [6] h = rms(x) * attn_norm; q, k, v; q/k head norms; NEOX RoPE.
      gguf_ops::RmsNorm(F(fused), b.attn_norm.f32(), F(normed), rows, H(),
                        c.rms_eps, stream);
      const auto* attn_in = Convolve(b.attn_conv, F(normed), 0, rows);
      Project(b.attn_q, attn_in, F(q), rows);
      Project(b.attn_k, attn_in, F(k), rows);
      Project(b.attn_v, attn_in, F(v), rows);
      gguf_ops::HeadRmsNorm(F(q), b.attn_q_norm.f32(), rows, c.heads,
                            c.head_dim, QW(), c.rms_eps, stream);
      draft_ops::RopeNeox(F(q), rows, c.heads, c.head_dim, QW(), position,
                          F(cos_table), F(sin_table), stream);
      // The block's K/V go into the cache past the context (llama.cpp's
      // build_attn writes them; they are dropped after the draft, [6]).
      StoreKv(l, rows, position);
      // [5] context keys in the window plus the whole block.
      if (TiledKeys())
        gguf_ops::TiledAttention128(F(q), keys[l].data(), values[l].data(),
                                    F(attention), rows, position,
                                    c.sliding_window, scale, stream, last_key);
      else
        draft_ops::BlockAttention(
            F(q), keys[l].data(), values[l].data(), F(attention), rows,
            position, last_key, c.heads, c.kv_heads, c.head_dim,
            c.sliding_window, scale, options.kv_fp32, stream);
      // x += wo . attention (no post norm, no gate).
      Project(b.attn_output, F(attention), F(branch), rows);
      gguf_ops::Add(F(fused), Convolve(b.attn_conv, F(branch), 1, rows),
                    rows * H(), stream);
      // x += down(silu(gate h2) * up h2), h2 = rms(x) * ffn_norm.
      gguf_ops::RmsNorm(F(fused), b.ffn_norm.f32(), F(normed), rows, H(),
                        c.rms_eps, stream);
      const auto* ffn_in = Convolve(b.ffn_conv, F(normed), 0, rows);
      Project(b.ffn_gate, ffn_in, F(gate), rows);
      Project(b.ffn_up, ffn_in, F(up), rows);
      gguf_ops::SwiGlu(F(gate), F(up), rows * c.ffn, stream);
      Project(b.ffn_down, F(gate), F(branch), rows);
      gguf_ops::Add(F(fused), Convolve(b.ffn_conv, F(branch), 1, rows),
                    rows * H(), stream);
    }
    // [7] output_norm over rows 1..n; the anchor row is not read.
    // The final residual branch has been added. Reuse its buffer for
    // output rows so AppendContext cannot overwrite the diagnostic capture.
    gguf_ops::RmsNorm(F(fused, H()), output_norm.f32(), F(branch), n, H(),
                      c.rms_eps, stream);
    last_hidden.clear();
    if (!c.dflash2)
      ReadHidden(n);
  }

  void ReadHidden(std::size_t n) {
    last_hidden.resize(n * H());
    Check(hipMemcpyAsync(last_hidden.data(), branch.data(),
                         last_hidden.size() * sizeof(float),
                         hipMemcpyDeviceToHost, stream),
          "read Muse-Glimmer DFlash block rows");
    Check(hipStreamSynchronize(stream), "wait for Muse-Glimmer DFlash block");
  }
};

HipDrafter::HipDrafter(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
HipDrafter::~HipDrafter() = default;

std::unique_ptr<HipDrafter> HipDrafter::Open(const DflashFiles& files,
                                             const HipDrafterOptions& options) {
  return std::unique_ptr<HipDrafter>(
      new HipDrafter(std::make_unique<Impl>(files, options)));
}

void HipDrafter::AppendContext(std::span<const float> tap_rows,
                               std::uint32_t first_position) {
  if (tap_rows.size() % impl_->FW() != 0)
    throw std::invalid_argument("DFlash AppendContext: row size mismatch");
  impl_->AppendContext(tap_rows.data(), tap_rows.size() / impl_->FW(),
                       first_position);
}
DeviceTapBuffer HipDrafter::BorrowTaps(Engine& engine, std::size_t rows) {
  // DFlash-2's selector synchronizes the draft stream before returning IDs,
  // so its temporary coefficients in features are dead at verification.
  // A session's EngineView computes on the shared GgufEngine.
  const auto* target = dynamic_cast<GgufEngine*>(&engine.Target());
  if (!impl_->options.device_taps || !impl_->c.dflash2 || !target ||
      target->options().prefill != PrefillRoute::kExact ||
      rows > plan::kChunkRows || target->config().hidden != impl_->H() ||
      impl_->c.target_layers.size() != 5)
    return {};
  return {F(impl_->features), rows * impl_->FW()};
}
void HipDrafter::AppendDeviceContext(std::size_t rows, std::uint32_t first) {
  impl_->AppendContext(nullptr, rows, first);
}
std::size_t HipDrafter::Sequences() const {
  return impl_->stash.size();
}
void HipDrafter::BindSequence(std::size_t i) {
  impl_->BindSequence(i);
}
void HipDrafter::CopySequence(std::size_t from, std::size_t to,
                              std::size_t n) {
  impl_->CopySequence(from, to, n);
}
void HipDrafter::Truncate(std::uint32_t n) {
  impl_->Truncate(n);
}
bool HipDrafter::SetConfidenceVerification(bool on, DraftHost& host) {
  // Both full-matrix scans must have succeeded. These also check that the
  // target and drafter use the 1.5 Q4_K graph. Other combinations keep the
  // previous accepted-count policy.
  const auto* engine = dynamic_cast<const GgufEngine*>(&host);
  impl_->confidence = on && engine && engine->HasUniformQ4() &&
                      impl_->uniform_q4 && impl_->options.narrow_rows &&
                      engine->options().narrow_rows &&
                      impl_->c.block_size == plan::kBlockRows;
  return impl_->confidence;
}
std::vector<TokenId> HipDrafter::Propose(TokenId anchor, std::uint32_t position,
                                         std::uint32_t n, DraftHost& host) {
  return impl_->Propose(anchor, position, n, host);
}
std::size_t HipDrafter::BlockSize() const {
  return impl_->c.block_size;
}
std::size_t HipDrafter::ContextLength() const {
  return impl_->length;
}
std::size_t HipDrafter::ContextLimit() const {
  return impl_->context;
}
const std::vector<float>& HipDrafter::LastHidden() const {
  if (impl_->last_hidden.empty() && impl_->hidden_rows)
    impl_->ReadHidden(impl_->hidden_rows);
  return impl_->last_hidden;
}
const DflashConfig& HipDrafter::config() const {
  return impl_->c;
}
const HipDrafterOptions& HipDrafter::options() const {
  return impl_->options;
}
const HipDrafterReport& HipDrafter::report() const {
  return impl_->report;
}
void HipDrafter::Synchronize() {
  Check(hipStreamSynchronize(impl_->stream),
        "wait for Muse-Glimmer DFlash stream");
}
void HipDrafter::SetNarrowRows(bool on) {
  impl_->options.narrow_rows = on;
}

std::unique_ptr<Drafter> CreateHipDrafter(const DflashFiles& files,
                                          std::uint32_t context,
                                          std::string* error,
                                          std::size_t sequences) {
  try {
    HipDrafterOptions options;
    options.context = context ? context : gguf_plan::kDefaultContext;
    options.sequences = sequences;
    // The device memory claim goes to the server log before any allocation.
    options.log = [](std::string_view line) {
      std::fprintf(stderr, "%.*s\n", static_cast<int>(line.size()),
                   line.data());
    };
    return HipDrafter::Open(files, options);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
  } catch (...) {
    if (error)
      *error = "Muse-Glimmer DFlash drafter: unknown failure";
  }
  return nullptr;
}

}  // namespace muse_glimmer
