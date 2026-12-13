// Test-only FP32 CPU reference of the Muse-Glimmer vision path. Own work
// (MIT). Accumulates in double; stores FP32. See vision_reference.hpp.
#include "vision_reference.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace muse_glimmer::vision::test {
namespace {

std::vector<float> Load(const TensorRecords& records, const VisionGeometry& g,
                        VisionTensor tensor, std::size_t layer = 0) {
  return ReadRecordAsFloat(RequireVisionTensor(records, g, tensor, layer));
}

// out[r][o] = sum_i in[r][i] * w[o][i] (+ b[o])
std::vector<float> Linear(const std::vector<float>& in, std::size_t rows,
                          std::size_t in_width, const std::vector<float>& w,
                          std::size_t out_width, const std::vector<float>* b) {
  if (in.size() != rows * in_width || w.size() != out_width * in_width)
    throw std::logic_error("reference linear: shape");
  std::vector<float> out(rows * out_width);
  for (std::size_t r = 0; r < rows; ++r) {
    const float* x = in.data() + r * in_width;
    for (std::size_t o = 0; o < out_width; ++o) {
      const float* wr = w.data() + o * in_width;
      double sum = b ? static_cast<double>((*b)[o]) : 0.0;
      for (std::size_t i = 0; i < in_width; ++i)
        sum += static_cast<double>(x[i]) * static_cast<double>(wr[i]);
      out[r * out_width + o] = static_cast<float>(sum);
    }
  }
  return out;
}

std::vector<float> LayerNorm(const std::vector<float>& in, std::size_t rows,
                             std::size_t width, const std::vector<float>& w,
                             const std::vector<float>& b, double eps) {
  std::vector<float> out(in.size());
  for (std::size_t r = 0; r < rows; ++r) {
    const float* x = in.data() + r * width;
    double mean = 0;
    for (std::size_t i = 0; i < width; ++i)
      mean += x[i];
    mean /= static_cast<double>(width);
    double var = 0;
    for (std::size_t i = 0; i < width; ++i)
      var += (x[i] - mean) * (x[i] - mean);
    var /= static_cast<double>(width);
    const double inv = 1.0 / std::sqrt(var + eps);
    for (std::size_t i = 0; i < width; ++i)
      out[r * width + i] = static_cast<float>((x[i] - mean) * inv * w[i] +
                                              static_cast<double>(b[i]));
  }
  return out;
}

void Gelu(std::vector<float>& values) {
  for (auto& v : values) {
    const double x = v;
    v = static_cast<float>(0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))));
  }
}

}  // namespace

ReferenceWeights LoadReferenceWeights(const TensorRecords& records,
                                      const VisionGeometry& g) {
  ValidateGeometry(g);
  using V = VisionTensor;
  ReferenceWeights w;
  w.patch_embed = Load(records, g, V::kPatchEmbed);
  w.position_table = Load(records, g, V::kPositionTable);
  w.ln_pre_w = Load(records, g, V::kLnPreWeight);
  w.ln_pre_b = Load(records, g, V::kLnPreBias);
  w.ln_post_w = Load(records, g, V::kLnPostWeight);
  w.ln_post_b = Load(records, g, V::kLnPostBias);
  w.adapter_fc1 = Load(records, g, V::kAdapterFc1);
  w.adapter_fc2 = Load(records, g, V::kAdapterFc2);
  w.projection = Load(records, g, V::kProjection);
  for (std::size_t l = 0; l < g.layers; ++l) {
    ReferenceLayer layer;
    layer.norm1_w = Load(records, g, V::kNorm1Weight, l);
    layer.norm1_b = Load(records, g, V::kNorm1Bias, l);
    layer.norm2_w = Load(records, g, V::kNorm2Weight, l);
    layer.norm2_b = Load(records, g, V::kNorm2Bias, l);
    layer.q_w = Load(records, g, V::kQWeight, l);
    layer.q_b = Load(records, g, V::kQBias, l);
    layer.k_w = Load(records, g, V::kKWeight, l);
    layer.k_b = Load(records, g, V::kKBias, l);
    layer.v_w = Load(records, g, V::kVWeight, l);
    layer.v_b = Load(records, g, V::kVBias, l);
    layer.proj_w = Load(records, g, V::kProjWeight, l);
    layer.proj_b = Load(records, g, V::kProjBias, l);
    layer.fc1_w = Load(records, g, V::kFc1Weight, l);
    layer.fc1_b = Load(records, g, V::kFc1Bias, l);
    layer.fc2_w = Load(records, g, V::kFc2Weight, l);
    layer.fc2_b = Load(records, g, V::kFc2Bias, l);
    w.layers.push_back(std::move(layer));
  }
  return w;
}

ReferenceTrace RunReference(const ReferenceWeights& w, const VisionGeometry& g,
                            std::span<const float> pixel_values,
                            std::size_t grid_h, std::size_t grid_w,
                            const PlanOptions& options) {
  const auto plan = MakeVisionPlan(g, grid_h, grid_w, options);
  const std::size_t n = plan.tokens, h = g.hidden, hd = g.head_dim();
  if (pixel_values.size() != n * g.patch_dim())
    throw std::invalid_argument("reference: pixel_values size " +
                                std::to_string(pixel_values.size()) + " for " +
                                std::to_string(n) + " patches");
  ReferenceTrace trace;

  // Patch embedding (no bias) plus the interpolated position table.
  std::vector<float> pixels(pixel_values.begin(), pixel_values.end());
  auto x = Linear(pixels, n, g.patch_dim(), w.patch_embed, h, nullptr);
  for (std::size_t t = 0; t < n; ++t)
    for (std::size_t d = 0; d < h; ++d) {
      double pos = 0;
      for (int k = 0; k < 4; ++k)
        pos += static_cast<double>(w.position_table[plan.taps[t][k] * h + d]) *
               plan.tap_weights[t][k];
      x[t * h + d] = static_cast<float>(x[t * h + d] + pos);
    }
  trace.embeddings = x;
  x = LayerNorm(x, n, h, w.ln_pre_w, w.ln_pre_b, g.layer_norm_eps);
  trace.ln_pre = x;

  // Attention groups: window id per raster token, or one group.
  std::vector<std::size_t> window_of(n, 0);
  std::vector<std::vector<std::size_t>> windows;
  for (std::size_t wi = 0; wi + 1 < plan.window_bounds.size(); ++wi) {
    windows.emplace_back();
    for (auto i = plan.window_bounds[wi]; i < plan.window_bounds[wi + 1]; ++i) {
      window_of[plan.window_order[i]] = wi;
      windows.back().push_back(plan.window_order[i]);
    }
  }
  std::vector<std::size_t> everyone(n);
  for (std::size_t i = 0; i < n; ++i)
    everyone[i] = i;

  // RoPE tables per raster token.
  const auto inverse = RopeInverseFrequencies(g);
  std::vector<float> cos_table(n * hd), sin_table(n * hd);
  for (std::size_t t = 0; t < n; ++t)
    RopeRow(inverse, plan.rope_positions[t], &cos_table[t * hd],
            &sin_table[t * hd]);
  auto rope = [&](std::vector<float>& v) {
    std::vector<float> rotated(hd);
    for (std::size_t t = 0; t < n; ++t)
      for (std::size_t head = 0; head < g.heads; ++head) {
        float* row = v.data() + t * h + head * hd;
        const std::size_t half = hd / 2;
        for (std::size_t j = 0; j < hd; ++j) {
          const float other = j < half ? -row[j + half] : row[j - half];
          rotated[j] =
              row[j] * cos_table[t * hd + j] + other * sin_table[t * hd + j];
        }
        std::copy(rotated.begin(), rotated.end(), row);
      }
  };

  const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  for (std::size_t l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[l];
    const bool full = g.full_layer[l] || !options.window_attention;
    auto normed = LayerNorm(x, n, h, L.norm1_w, L.norm1_b, g.layer_norm_eps);
    auto q = Linear(normed, n, h, L.q_w, h, &L.q_b);
    auto k = Linear(normed, n, h, L.k_w, h, &L.k_b);
    auto v = Linear(normed, n, h, L.v_w, h, &L.v_b);
    rope(q);
    rope(k);
    std::vector<float> attended(n * h);
    std::vector<double> scores;
    for (std::size_t t = 0; t < n; ++t) {
      const auto& keys = full ? everyone : windows[window_of[t]];
      for (std::size_t head = 0; head < g.heads; ++head) {
        const float* qr = q.data() + t * h + head * hd;
        scores.assign(keys.size(), 0.0);
        double best = -1e300;
        for (std::size_t s = 0; s < keys.size(); ++s) {
          const float* kr = k.data() + keys[s] * h + head * hd;
          double dot = 0;
          for (std::size_t d = 0; d < hd; ++d)
            dot += static_cast<double>(qr[d]) * kr[d];
          scores[s] = dot * scale;
          best = std::max(best, scores[s]);
        }
        double total = 0;
        for (auto& s : scores) {
          s = std::exp(s - best);
          total += s;
        }
        for (std::size_t d = 0; d < hd; ++d) {
          double acc = 0;
          for (std::size_t s = 0; s < keys.size(); ++s)
            acc += scores[s] * v[keys[s] * h + head * hd + d];
          attended[t * h + head * hd + d] = static_cast<float>(acc / total);
        }
      }
    }
    auto projected = Linear(attended, n, h, L.proj_w, h, &L.proj_b);
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = static_cast<float>(static_cast<double>(x[i]) + projected[i]);
    auto normed2 = LayerNorm(x, n, h, L.norm2_w, L.norm2_b, g.layer_norm_eps);
    auto hidden = Linear(normed2, n, h, L.fc1_w, g.mlp, &L.fc1_b);
    Gelu(hidden);
    auto mlp = Linear(hidden, n, g.mlp, L.fc2_w, h, &L.fc2_b);
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = static_cast<float>(static_cast<double>(x[i]) + mlp[i]);
    trace.layers.push_back(x);
  }

  x = LayerNorm(x, n, h, w.ln_post_w, w.ln_post_b, g.layer_norm_eps);
  const std::size_t a = g.merge_area(), m = plan.merged_tokens;
  trace.tower.assign(m * g.out_hidden, 0.0F);
  for (std::size_t r = 0; r < m; ++r)
    for (std::size_t kk = 0; kk < a; ++kk) {
      const std::size_t src = plan.merge_order[r * a + kk];
      for (std::size_t d = 0; d < h; ++d)
        trace.tower[r * g.out_hidden + d * a + kk] = x[src * h + d];
    }
  trace.adapter =
      Linear(trace.tower, m, g.out_hidden, w.adapter_fc1, g.projector, nullptr);
  Gelu(trace.adapter);
  trace.adapter = Linear(trace.adapter, m, g.projector, w.adapter_fc2,
                         g.projector, nullptr);
  Gelu(trace.adapter);
  trace.projection = Linear(trace.adapter, m, g.projector, w.projection,
                            g.text_hidden, nullptr);
  trace.features = trace.projection;
  for (std::size_t r = 0; r < m; ++r) {
    float* row = trace.features.data() + r * g.text_hidden;
    double sum = 0;
    for (std::size_t d = 0; d < g.text_hidden; ++d)
      sum += static_cast<double>(row[d]) * row[d];
    const double inv = std::pow(
        sum / static_cast<double>(g.text_hidden) + g.feature_norm_eps, -0.5);
    for (std::size_t d = 0; d < g.text_hidden; ++d)
      row[d] = static_cast<float>(row[d] * inv);
  }
  return trace;
}

ImageFeatures ReferenceImageEncoder::Encode(const PreparedImage& image) {
  auto trace = RunReference(weights_, geometry_, image.pixel_values,
                            image.grid_h, image.grid_w);
  ImageFeatures out;
  out.width = geometry_.text_hidden;
  out.tokens = trace.features.size() / out.width;
  out.rows = std::move(trace.features);
  return out;
}

}  // namespace muse_glimmer::vision::test
