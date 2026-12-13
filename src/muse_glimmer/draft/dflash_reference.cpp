// Own work (MIT). Specification: docs/MODEL-CONTRACTS.md, "DFlash drafter
// graph", which cites llama.cpp b11719 src/models/dflash.cpp and
// common/speculative.cpp line by line.
#include "dflash_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>

#include "dflash_dequant.hpp"

namespace muse_glimmer {
namespace {
using gufo::core::GgmlType;

std::vector<float> Dequantize(const DflashTensor& tensor) {
  const std::size_t elements = static_cast<std::size_t>(tensor.in * tensor.out);
  std::vector<float> out(elements);
  switch (tensor.type) {
    case GgmlType::kF32:
      std::memcpy(out.data(), tensor.data, elements * sizeof(float));
      break;
    case GgmlType::kQ4_K:
      draft_testing::DequantizeQ4K(tensor.data, out.data(), elements);
      break;
    case GgmlType::kQ6_K:
      draft_testing::DequantizeQ6K(tensor.data, out.data(), elements);
      break;
    default:
      throw std::invalid_argument("DFlash reference: unsupported tensor type");
  }
  return out;
}

// y[o] = sum_i w[o * in + i] * x[i]; the sum is carried in double so that the
// reference is the accurate side of every comparison.
void MatVec(const std::vector<float>& w, std::size_t out_width,
            std::size_t in_width, const float* x, float* y) {
  for (std::size_t o = 0; o < out_width; ++o) {
    const float* row = w.data() + o * in_width;
    double sum = 0.0;
    for (std::size_t i = 0; i < in_width; ++i)
      sum += static_cast<double>(row[i]) * static_cast<double>(x[i]);
    y[o] = static_cast<float>(sum);
  }
}

// x * rsqrt(mean(x^2) + eps) * w over `width` values (ggml_rms_norm, then the
// weight multiply of build_norm: src/llama-graph.cpp:1720-1750).
void RmsNorm(const float* x, const float* weight, std::size_t width, float eps,
             float* y) {
  double ss = 0.0;
  for (std::size_t i = 0; i < width; ++i)
    ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const float scale = static_cast<float>(
      1.0 / std::sqrt(ss / static_cast<double>(width) + eps));
  for (std::size_t i = 0; i < width; ++i)
    y[i] = x[i] * scale * (weight ? weight[i] : 1.0F);
}

// NEOX rotary embedding of one head vector: pairs (i, i + dim / 2).
void RopeNeox(float* v, std::size_t dim, std::size_t position, double base) {
  const std::size_t half = dim / 2;
  for (std::size_t i = 0; i < half; ++i) {
    const double theta = static_cast<double>(position) *
                         std::pow(base, -2.0 * static_cast<double>(i) /
                                            static_cast<double>(dim));
    const float c = static_cast<float>(std::cos(theta));
    const float s = static_cast<float>(std::sin(theta));
    const float x0 = v[i];
    const float x1 = v[i + half];
    v[i] = x0 * c - x1 * s;
    v[i + half] = x0 * s + x1 * c;
  }
}

}  // namespace

DflashReference::DflashReference(const DflashFiles& files,
                                 std::size_t context_limit,
                                 DflashReferenceOptions options)
    : config_(files.config()), options_(options), limit_(context_limit) {
  const auto& c = config_;
  const std::size_t elements =
      c.feature_width() * c.hidden +
      c.blocks * (2 * c.q_width() * c.hidden + 2 * c.kv_width() * c.hidden +
                  3 * c.ffn * c.hidden);
  if (elements > (std::size_t{1} << 27))
    throw std::invalid_argument(
        "DFlash reference: the model is too large for the FP32 test reference");
  fc_ = Dequantize(files.fc());
  enc_norm_ = Dequantize(files.enc_output_norm());
  output_norm_ = Dequantize(files.output_norm());
  for (const auto& b : files.blocks()) {
    Layer layer;
    layer.wq = Dequantize(b.attn_q);
    layer.wk = Dequantize(b.attn_k);
    layer.wv = Dequantize(b.attn_v);
    layer.wo = Dequantize(b.attn_output);
    layer.gate = Dequantize(b.ffn_gate);
    layer.up = Dequantize(b.ffn_up);
    layer.down = Dequantize(b.ffn_down);
    layer.attn_norm = Dequantize(b.attn_norm);
    layer.ffn_norm = Dequantize(b.ffn_norm);
    layer.q_norm = Dequantize(b.attn_q_norm);
    layer.k_norm = Dequantize(b.attn_k_norm);
    layers_.push_back(std::move(layer));
  }
}

void DflashReference::AppendContext(std::span<const float> tap_rows,
                                    std::uint32_t first_position) {
  const auto& c = config_;
  const std::size_t width = c.feature_width();
  if (first_position != length_)
    throw std::invalid_argument("DFlash AppendContext: first_position " +
                                std::to_string(first_position) +
                                " is not the context length " +
                                std::to_string(length_));
  if (tap_rows.size() % width != 0)
    throw std::invalid_argument("DFlash AppendContext: row size mismatch");
  const std::size_t rows = tap_rows.size() / width;
  if (length_ + rows > limit_)
    throw std::length_error("DFlash AppendContext: context limit");
  std::vector<float> fused(c.hidden), normed(c.hidden);
  std::vector<float> k(c.kv_width()), v(c.kv_width());
  for (std::size_t r = 0; r < rows; ++r) {
    // Feature fusion: fc, then enc.output_norm (src/models/dflash.cpp:856-857).
    MatVec(fc_, c.hidden, width, tap_rows.data() + r * width, fused.data());
    if (options_.skip_enc_norm)
      normed = fused;
    else
      RmsNorm(fused.data(), enc_norm_.data(), c.hidden, c.rms_eps,
              normed.data());
    const std::size_t position = length_ + r;
    for (auto& layer : layers_) {
      MatVec(layer.wk, c.kv_width(), c.hidden, normed.data(), k.data());
      MatVec(layer.wv, c.kv_width(), c.hidden, normed.data(), v.data());
      for (std::size_t h = 0; h < c.kv_heads; ++h) {
        float* head = k.data() + h * c.head_dim;
        std::vector<float> tmp(c.head_dim);
        RmsNorm(head, layer.k_norm.data(), c.head_dim, c.rms_eps, tmp.data());
        std::copy(tmp.begin(), tmp.end(), head);
        RopeNeox(head, c.head_dim, position, c.rope_base);
      }
      layer.ctx_k.insert(layer.ctx_k.end(), k.begin(), k.end());
      layer.ctx_v.insert(layer.ctx_v.end(), v.begin(), v.end());
    }
  }
  length_ += rows;
}

void DflashReference::Truncate(std::uint32_t n) {
  if (n > length_)
    throw std::invalid_argument("DFlash Truncate beyond the context length");
  length_ = n;
  for (auto& layer : layers_) {
    layer.ctx_k.resize(length_ * config_.kv_width());
    layer.ctx_v.resize(length_ * config_.kv_width());
  }
}

std::vector<TokenId> DflashReference::Propose(TokenId anchor,
                                              std::uint32_t position,
                                              std::uint32_t n,
                                              DraftHost& host) {
  const auto& c = config_;
  if (n == 0 || n + 1 > c.block_size)
    throw std::invalid_argument(
        "DFlash Propose: n must be in [1, block_size - 1]");
  if (position != length_)
    throw std::invalid_argument(
        "DFlash Propose: the context holds " + std::to_string(length_) +
        " positions, expected " + std::to_string(position));
  const std::size_t rows = std::size_t{n} + 1;
  const std::size_t hidden = c.hidden;

  // Block input: [anchor, mask * n] through the target's embedding rows
  // (src/models/dflash.cpp:947, common/speculative.cpp:1301).
  std::vector<TokenId> block_ids(rows, static_cast<TokenId>(c.mask_token_id));
  block_ids[0] = anchor;
  std::vector<float> x = host.EmbedRows(block_ids);
  if (x.size() != rows * hidden)
    throw std::runtime_error(
        "DFlash Propose: EmbedRows returned the wrong size");

  const std::size_t group = c.heads / c.kv_heads;
  const float kq_scale = 1.0F / std::sqrt(static_cast<float>(c.head_dim));
  std::vector<float> normed(hidden), q(c.q_width()), k(c.kv_width()),
      v(c.kv_width());
  std::vector<float> block_k(rows * c.kv_width()), block_v(rows * c.kv_width());
  std::vector<float> block_q(rows * c.q_width());
  std::vector<float> attn(rows * c.q_width());
  std::vector<float> projected(hidden), gate(c.ffn), up(c.ffn), tmp(c.head_dim);

  for (auto& layer : layers_) {
    for (std::size_t r = 0; r < rows; ++r) {
      RmsNorm(x.data() + r * hidden, layer.attn_norm.data(), hidden, c.rms_eps,
              normed.data());
      MatVec(layer.wq, c.q_width(), hidden, normed.data(), q.data());
      MatVec(layer.wk, c.kv_width(), hidden, normed.data(), k.data());
      MatVec(layer.wv, c.kv_width(), hidden, normed.data(), v.data());
      const std::size_t pos = position + r;
      for (std::size_t h = 0; h < c.heads; ++h) {
        float* head = q.data() + h * c.head_dim;
        RmsNorm(head, layer.q_norm.data(), c.head_dim, c.rms_eps, tmp.data());
        std::copy(tmp.begin(), tmp.end(), head);
        RopeNeox(head, c.head_dim, pos, c.rope_base);
      }
      for (std::size_t h = 0; h < c.kv_heads; ++h) {
        float* head = k.data() + h * c.head_dim;
        RmsNorm(head, layer.k_norm.data(), c.head_dim, c.rms_eps, tmp.data());
        std::copy(tmp.begin(), tmp.end(), head);
        RopeNeox(head, c.head_dim, pos, c.rope_base);
      }
      std::copy(q.begin(), q.end(), block_q.begin() + r * c.q_width());
      std::copy(k.begin(), k.end(), block_k.begin() + r * c.kv_width());
      std::copy(v.begin(), v.end(), block_v.begin() + r * c.kv_width());
    }
    // Attention: context keys inside the window plus the whole block
    // (non-causal), src/llama-kv-cache.cpp:1672-1707 and llama-hparams.h:513.
    for (std::size_t r = 0; r < rows; ++r) {
      const std::size_t qpos = position + r;
      for (std::size_t h = 0; h < c.heads; ++h) {
        const std::size_t kvh = h / group;
        const float* qh = block_q.data() + r * c.q_width() + h * c.head_dim;
        std::vector<double> score;
        std::vector<const float*> values;
        const auto visible = [&](std::size_t kpos) {
          if (options_.ignore_window)
            return true;
          return static_cast<std::int64_t>(qpos) -
                     static_cast<std::int64_t>(kpos) <
                 static_cast<std::int64_t>(c.sliding_window);
        };
        const auto add_key = [&](const float* key, const float* value) {
          double dot = 0.0;
          for (std::size_t d = 0; d < c.head_dim; ++d)
            dot += static_cast<double>(qh[d]) * static_cast<double>(key[d]);
          score.push_back(dot * static_cast<double>(kq_scale));
          values.push_back(value);
        };
        for (std::size_t j = 0; j < length_; ++j)
          if (visible(j))
            add_key(layer.ctx_k.data() + j * c.kv_width() + kvh * c.head_dim,
                    layer.ctx_v.data() + j * c.kv_width() + kvh * c.head_dim);
        for (std::size_t b = 0; b < rows; ++b) {
          if (options_.causal_block && b > r)
            continue;
          if (!visible(position + b))
            continue;
          add_key(block_k.data() + b * c.kv_width() + kvh * c.head_dim,
                  block_v.data() + b * c.kv_width() + kvh * c.head_dim);
        }
        const double top = *std::max_element(score.begin(), score.end());
        double denom = 0.0;
        for (auto& s : score) {
          s = std::exp(s - top);
          denom += s;
        }
        float* out = attn.data() + r * c.q_width() + h * c.head_dim;
        for (std::size_t d = 0; d < c.head_dim; ++d) {
          double acc = 0.0;
          for (std::size_t i = 0; i < score.size(); ++i)
            acc += score[i] * static_cast<double>(values[i][d]);
          out[d] = static_cast<float>(acc / denom);
        }
      }
    }
    // Output projection and residual, then the SwiGLU FFN and its residual
    // (src/models/dflash.cpp:988-1038; no post norms, no gate on attention).
    for (std::size_t r = 0; r < rows; ++r) {
      MatVec(layer.wo, hidden, c.q_width(), attn.data() + r * c.q_width(),
             projected.data());
      float* xr = x.data() + r * hidden;
      for (std::size_t i = 0; i < hidden; ++i)
        xr[i] += projected[i];
      RmsNorm(xr, layer.ffn_norm.data(), hidden, c.rms_eps, normed.data());
      MatVec(layer.gate, c.ffn, hidden, normed.data(), gate.data());
      MatVec(layer.up, c.ffn, hidden, normed.data(), up.data());
      for (std::size_t i = 0; i < c.ffn; ++i)
        gate[i] = gate[i] / (1.0F + std::exp(-gate[i])) * up[i];
      MatVec(layer.down, hidden, c.ffn, gate.data(), projected.data());
      for (std::size_t i = 0; i < hidden; ++i)
        xr[i] += projected[i];
    }
  }

  // Output path: output_norm over the rows 1..n, then the target's head.
  last_hidden_.assign(std::size_t{n} * hidden, 0.0F);
  for (std::size_t r = 1; r < rows; ++r)
    RmsNorm(x.data() + r * hidden, output_norm_.data(), hidden, c.rms_eps,
            last_hidden_.data() + (r - 1) * hidden);
  return host.HeadArgmax(last_hidden_, n);
}

}  // namespace muse_glimmer
