// Muse-Glimmer vision tower on the device. See vision.hpp. Own work (MIT).
// Written and compiled; not executed in the code round.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "plan.hpp"
#include "vision.hpp"
#include "vision_ops.hpp"

namespace muse_glimmer::vision {
namespace {

using device::Bf16;
using device::Buffer;
using device::Check;

// FP32 attention scores per chunk of query rows (bf16 probabilities beside).
constexpr std::size_t kScoreBudgetBytes = std::size_t{256} << 20;

std::size_t AttentionChunk(std::size_t heads, std::size_t keys,
                           std::size_t queries) {
  const std::size_t per_query = heads * keys * sizeof(float);
  const std::size_t chunk =
      std::max<std::size_t>(1, kScoreBudgetBytes / per_query);
  return std::min(chunk, std::max<std::size_t>(1, queries));
}

template<typename T>
void CopyIn(Buffer& buffer, const std::vector<T>& values, hipStream_t stream) {
  buffer.Reserve(values.size() * sizeof(T));
  Check(hipMemcpyAsync(buffer.data(), values.data(), values.size() * sizeof(T),
                       hipMemcpyHostToDevice, stream),
        "hipMemcpyAsync to device");
}

}  // namespace

struct DeviceVisionEncoder::Impl {
  struct Layer {
    Buffer norm1_w, norm1_b, norm2_w, norm2_b, q_w, q_b, k_w, k_b, v_w, v_b;
    Buffer proj_w, proj_b, fc1_w, fc1_b, fc2_w, fc2_b;
  };

  VisionGeometry g;
  std::function<bool()> cancelled;
  hipStream_t stream = nullptr;
  std::unique_ptr<device::Ops> ops;
  std::size_t resident = 0;

  Buffer patch_embed, position_table, ln_pre_w, ln_pre_b, ln_post_w, ln_post_b;
  Buffer adapter_fc1, adapter_fc2, projection;
  std::vector<Layer> layers;

  // Scratch, grown to the largest image seen.
  Buffer pixels_f32, pixels, embed, x, normed, q, k, v, attended, partial,
      hidden;
  Buffer taps, tap_weights, order, cos, sin, scores, probs, merge_source,
      merged;
  Buffer adapter1, adapter2, projected, features, tower_f32;

  Impl(const VisionWeightSource& records, VisionGeometry geometry,
       std::function<bool()> cancel)
      : g(std::move(geometry)), cancelled(std::move(cancel)) {
    ValidateGeometry(g);
    Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
          "hipStreamCreate");
    try {
      ops = std::make_unique<device::Ops>(stream);
      using V = VisionTensor;
      Upload(patch_embed, records, V::kPatchEmbed);
      Upload(position_table, records, V::kPositionTable);
      Upload(ln_pre_w, records, V::kLnPreWeight);
      Upload(ln_pre_b, records, V::kLnPreBias);
      Upload(ln_post_w, records, V::kLnPostWeight);
      Upload(ln_post_b, records, V::kLnPostBias);
      Upload(adapter_fc1, records, V::kAdapterFc1);
      Upload(adapter_fc2, records, V::kAdapterFc2);
      Upload(projection, records, V::kProjection);
      layers.resize(g.layers);
      for (std::size_t l = 0; l < g.layers; ++l) {
        auto& L = layers[l];
        Upload(L.norm1_w, records, V::kNorm1Weight, l);
        Upload(L.norm1_b, records, V::kNorm1Bias, l);
        Upload(L.norm2_w, records, V::kNorm2Weight, l);
        Upload(L.norm2_b, records, V::kNorm2Bias, l);
        Upload(L.q_w, records, V::kQWeight, l);
        Upload(L.q_b, records, V::kQBias, l);
        Upload(L.k_w, records, V::kKWeight, l);
        Upload(L.k_b, records, V::kKBias, l);
        Upload(L.v_w, records, V::kVWeight, l);
        Upload(L.v_b, records, V::kVBias, l);
        Upload(L.proj_w, records, V::kProjWeight, l);
        Upload(L.proj_b, records, V::kProjBias, l);
        Upload(L.fc1_w, records, V::kFc1Weight, l);
        Upload(L.fc1_b, records, V::kFc1Bias, l);
        Upload(L.fc2_w, records, V::kFc2Weight, l);
        Upload(L.fc2_b, records, V::kFc2Bias, l);
      }
    } catch (...) {
      ops.reset();
      (void)hipStreamDestroy(stream);
      throw;
    }
  }

  ~Impl() {
    if (stream) {
      (void)hipStreamSynchronize(stream);
      ops.reset();
      (void)hipStreamDestroy(stream);
    }
  }

  void Upload(Buffer& buffer, const VisionWeightSource& source,
              VisionTensor tensor, std::size_t layer = 0) {
    const auto total = source.Bytes(tensor, layer);
    buffer.Reserve(static_cast<std::size_t>(total));
    auto* base = static_cast<char*>(buffer.data());
    std::uint64_t delivered = 0;
    source.Stream(tensor, layer,
                  [&](std::uint64_t offset, std::span<const std::byte> bytes) {
                    if (offset != delivered || offset + bytes.size() > total)
                      throw std::runtime_error(
                          "Muse-Glimmer vision: weight source delivered "
                          "chunks out of order");
                    Check(hipMemcpy(base + offset, bytes.data(), bytes.size(),
                                    hipMemcpyHostToDevice),
                          "weight upload");
                    delivered += bytes.size();
                  });
    if (delivered != total)
      throw std::runtime_error(
          "Muse-Glimmer vision: weight source delivered a short tensor");
    resident += static_cast<std::size_t>(total);
  }

  std::size_t ScratchBytes(std::size_t n) const {
    const std::size_t h = g.hidden, hd = g.head_dim(), a = g.merge_area(),
                      m = n / a;
    const std::size_t chunk = AttentionChunk(g.heads, n, n);
    return n * g.patch_dim() * (4 + 2) +  // pixels f32 + bf16
           n * h * 2 * 8 +  // embed, x, normed, q, k, v, attended, partial
           n * g.mlp * 2 +  // hidden
           n * 4 * (4 + 4) + n * 4 +        // taps, tap weights, order
           n * hd * 4 * 2 +                 // cos, sin
           g.heads * chunk * n * (4 + 2) +  // scores, probs
           m * a * 4 +
           m * g.out_hidden * (2 + 4) +  // merge source, merged, tower f32
           m * g.projector * 2 * 2 + m * g.text_hidden * (2 + 4);
  }

  void CheckCancelled() const {
    if (cancelled && cancelled())
      throw std::runtime_error("cancelled");
  }

  ImageFeatures Run(const std::vector<float>& pixel_values, std::size_t grid_h,
                    std::size_t grid_w, std::vector<float>* tower) {
    const auto plan = MakeVisionPlan(g, grid_h, grid_w);
    const std::size_t n = plan.tokens, h = g.hidden, hd = g.head_dim();
    const std::size_t a = g.merge_area(), m = plan.merged_tokens;
    if (pixel_values.size() != n * g.patch_dim())
      throw std::invalid_argument(
          "Muse-Glimmer vision: " + std::to_string(pixel_values.size()) +
          " pixel values for " + std::to_string(n) + " patches");
    auto& o = *ops;

    // Host tables (kept alive until the final synchronisation).
    std::vector<std::uint32_t> tap_index(n * 4);
    std::vector<float> tap_weight(n * 4);
    for (std::size_t t = 0; t < n; ++t)
      for (int i = 0; i < 4; ++i) {
        tap_index[t * 4 + i] = plan.taps[t][i];
        tap_weight[t * 4 + i] = plan.tap_weights[t][i];
      }
    const auto inverse_frequencies = RopeInverseFrequencies(g);
    std::vector<float> cos_rows(n * hd), sin_rows(n * hd);
    std::vector<std::uint32_t> position_of(n);
    for (std::size_t i = 0; i < n; ++i) {
      const auto raster = plan.window_order[i];
      position_of[raster] = static_cast<std::uint32_t>(i);
      RopeRow(inverse_frequencies, plan.rope_positions[raster],
              &cos_rows[i * hd], &sin_rows[i * hd]);
    }
    // The reference casts cos and sin to the activation dtype (BF16).
    for (auto& c : cos_rows)
      c = device::HostFromBf16(device::HostToBf16(c));
    for (auto& s : sin_rows)
      s = device::HostFromBf16(device::HostToBf16(s));
    std::vector<std::uint32_t> source(m * a);
    for (std::size_t i = 0; i < m * a; ++i)
      source[i] = position_of[plan.merge_order[i]];

    const auto bytes = [](std::size_t count, std::size_t width) {
      return count * width;
    };
    pixels.Reserve(bytes(n * g.patch_dim(), 2));
    for (Buffer* b : {&embed, &x, &normed, &q, &k, &v, &attended, &partial})
      b->Reserve(bytes(n * h, 2));
    hidden.Reserve(bytes(n * g.mlp, 2));
    const std::size_t full_chunk = AttentionChunk(g.heads, n, n);
    scores.Reserve(bytes(g.heads * full_chunk * n, 4));
    probs.Reserve(bytes(g.heads * full_chunk * n, 2));
    merged.Reserve(bytes(m * g.out_hidden, 2));
    adapter1.Reserve(bytes(m * g.projector, 2));
    adapter2.Reserve(bytes(m * g.projector, 2));
    projected.Reserve(bytes(m * g.text_hidden, 2));
    features.Reserve(bytes(m * g.text_hidden, 4));

    CopyIn(pixels_f32, pixel_values, stream);
    CopyIn(taps, tap_index, stream);
    CopyIn(tap_weights, tap_weight, stream);
    CopyIn(order, plan.window_order, stream);
    CopyIn(cos, cos_rows, stream);
    CopyIn(sin, sin_rows, stream);
    CopyIn(merge_source, source, stream);

    // Patch embedding (no bias) and the interpolated position table.
    o.F32ToBf16(pixels_f32.as<float>(), pixels.as<Bf16>(), n * g.patch_dim());
    o.Linear(pixels.as<Bf16>(), patch_embed.as<Bf16>(), nullptr,
             embed.as<Bf16>(), n, h, g.patch_dim());
    o.AddPositions(embed.as<Bf16>(), position_table.as<Bf16>(),
                   taps.as<std::uint32_t>(), tap_weights.as<float>(), n, h);
    const auto eps = static_cast<float>(g.layer_norm_eps);
    o.LayerNorm(embed.as<Bf16>(), ln_pre_w.as<Bf16>(), ln_pre_b.as<Bf16>(),
                normed.as<Bf16>(), n, h, eps);
    // Window order from here to ln_post.
    o.GatherRows(normed.as<Bf16>(), order.as<std::uint32_t>(), x.as<Bf16>(), n,
                 h);

    const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
    for (std::size_t l = 0; l < g.layers; ++l) {
      CheckCancelled();
      const auto& L = layers[l];
      o.LayerNorm(x.as<Bf16>(), L.norm1_w.as<Bf16>(), L.norm1_b.as<Bf16>(),
                  normed.as<Bf16>(), n, h, eps);
      o.Linear(normed.as<Bf16>(), L.q_w.as<Bf16>(), L.q_b.as<Bf16>(),
               q.as<Bf16>(), n, h, h);
      o.Linear(normed.as<Bf16>(), L.k_w.as<Bf16>(), L.k_b.as<Bf16>(),
               k.as<Bf16>(), n, h, h);
      o.Linear(normed.as<Bf16>(), L.v_w.as<Bf16>(), L.v_b.as<Bf16>(),
               v.as<Bf16>(), n, h, h);
      o.Rope(q.as<Bf16>(), cos.as<float>(), sin.as<float>(), n, g.heads, hd);
      o.Rope(k.as<Bf16>(), cos.as<float>(), sin.as<float>(), n, g.heads, hd);
      if (g.full_layer[l]) {
        o.Attention(q.as<Bf16>(), k.as<Bf16>(), v.as<Bf16>(),
                    attended.as<Bf16>(), 0, n, 0, n, g.heads, hd, scale,
                    scores.as<float>(), probs.as<Bf16>(), full_chunk);
      } else {
        for (std::size_t w = 0; w + 1 < plan.window_bounds.size(); ++w) {
          const std::size_t begin = plan.window_bounds[w],
                            end = plan.window_bounds[w + 1];
          o.Attention(q.as<Bf16>(), k.as<Bf16>(), v.as<Bf16>(),
                      attended.as<Bf16>(), begin, end, begin, end, g.heads, hd,
                      scale, scores.as<float>(), probs.as<Bf16>(),
                      AttentionChunk(g.heads, end - begin, end - begin));
        }
      }
      o.Linear(attended.as<Bf16>(), L.proj_w.as<Bf16>(), L.proj_b.as<Bf16>(),
               partial.as<Bf16>(), n, h, h);
      o.Add(x.as<Bf16>(), partial.as<Bf16>(), n * h);
      o.LayerNorm(x.as<Bf16>(), L.norm2_w.as<Bf16>(), L.norm2_b.as<Bf16>(),
                  normed.as<Bf16>(), n, h, eps);
      o.Linear(normed.as<Bf16>(), L.fc1_w.as<Bf16>(), L.fc1_b.as<Bf16>(),
               hidden.as<Bf16>(), n, g.mlp, h);
      o.Gelu(hidden.as<Bf16>(), n * g.mlp);
      o.Linear(hidden.as<Bf16>(), L.fc2_w.as<Bf16>(), L.fc2_b.as<Bf16>(),
               partial.as<Bf16>(), n, h, g.mlp);
      o.Add(x.as<Bf16>(), partial.as<Bf16>(), n * h);
    }
    CheckCancelled();

    // ln_post (per token, order-free), back to raster through the merge.
    o.LayerNorm(x.as<Bf16>(), ln_post_w.as<Bf16>(), ln_post_b.as<Bf16>(),
                normed.as<Bf16>(), n, h, eps);
    o.MergeGather(normed.as<Bf16>(), merge_source.as<std::uint32_t>(),
                  merged.as<Bf16>(), m, h, a);
    o.Linear(merged.as<Bf16>(), adapter_fc1.as<Bf16>(), nullptr,
             adapter1.as<Bf16>(), m, g.projector, g.out_hidden);
    o.Gelu(adapter1.as<Bf16>(), m * g.projector);
    o.Linear(adapter1.as<Bf16>(), adapter_fc2.as<Bf16>(), nullptr,
             adapter2.as<Bf16>(), m, g.projector, g.projector);
    o.Gelu(adapter2.as<Bf16>(), m * g.projector);
    o.Linear(adapter2.as<Bf16>(), projection.as<Bf16>(), nullptr,
             projected.as<Bf16>(), m, g.text_hidden, g.projector);
    o.RmsNormToF32(projected.as<Bf16>(), features.as<float>(), m, g.text_hidden,
                   static_cast<float>(g.feature_norm_eps));

    ImageFeatures out;
    out.tokens = m;
    out.width = g.text_hidden;
    out.rows.resize(m * g.text_hidden);
    Check(hipMemcpyAsync(out.rows.data(), features.data(),
                         out.rows.size() * sizeof(float), hipMemcpyDeviceToHost,
                         stream),
          "features download");
    if (tower) {
      tower_f32.Reserve(bytes(m * g.out_hidden, 4));
      o.Bf16ToF32(merged.as<Bf16>(), tower_f32.as<float>(), m * g.out_hidden);
      tower->resize(m * g.out_hidden);
      Check(hipMemcpyAsync(tower->data(), tower_f32.data(),
                           tower->size() * sizeof(float), hipMemcpyDeviceToHost,
                           stream),
            "tower download");
    }
    Check(hipStreamSynchronize(stream), "vision synchronize");
    return out;
  }
};

DeviceVisionEncoder::DeviceVisionEncoder(const TensorRecords& records,
                                         VisionGeometry geometry,
                                         std::function<bool()> cancelled)
    // The temporary source lives to the end of the delegated constructor.
    : DeviceVisionEncoder(*MakeSafetensorsSource(records, geometry), geometry,
                          std::move(cancelled)) {}

DeviceVisionEncoder::DeviceVisionEncoder(const VisionWeightSource& source,
                                         VisionGeometry geometry,
                                         std::function<bool()> cancelled)
    : impl_(std::make_unique<Impl>(source, std::move(geometry),
                                   std::move(cancelled))) {}

DeviceVisionEncoder::~DeviceVisionEncoder() = default;

ImageFeatures DeviceVisionEncoder::Encode(const PreparedImage& image) {
  if (image.patch_dim != impl_->g.patch_dim())
    throw std::invalid_argument(
        "Muse-Glimmer vision: patch width " + std::to_string(image.patch_dim) +
        ", expected " + std::to_string(impl_->g.patch_dim()));
  return impl_->Run(image.pixel_values, image.grid_h, image.grid_w, nullptr);
}

ImageFeatures DeviceVisionEncoder::EncodePixels(
    const std::vector<float>& pixel_values, std::size_t grid_h,
    std::size_t grid_w, std::vector<float>* tower) {
  return impl_->Run(pixel_values, grid_h, grid_w, tower);
}

std::size_t DeviceVisionEncoder::ResidentBytes() const {
  return impl_->resident;
}

std::size_t DeviceVisionEncoder::ScratchBytesFor(std::size_t patches) const {
  return impl_->ScratchBytes(patches);
}

const VisionGeometry& DeviceVisionEncoder::geometry() const {
  return impl_->g;
}

}  // namespace muse_glimmer::vision
