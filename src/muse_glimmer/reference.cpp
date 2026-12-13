// SPDX-License-Identifier: MIT
// TEST-ONLY scalar FP32 reference of the Muse-Glimmer text decoder. See
// reference.hpp for donor credit. Every semantic below is taken from
// transformers 5.17.0 modeling_muse_glimmer.py (line numbers in
// docs/MODEL-CONTRACTS.md).
#include "reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "model_files.hpp"

namespace muse_glimmer {
namespace {
namespace j = gufo::json;

[[noreturn]] void Bad(const std::string& what) {
  throw std::invalid_argument("muse_glimmer reference: " + what);
}

const j::Value& Need(const j::Value& object, const char* key) {
  const auto* found = object.find(key);
  if (!found)
    Bad(std::string("config field missing: ") + key);
  return *found;
}
double NeedNumber(const j::Value& object, const char* key) {
  const auto& v = Need(object, key);
  if (!v.is_number())
    Bad(std::string("config field is not a number: ") + key);
  return v.as_double();
}
std::size_t NeedSize(const j::Value& object, const char* key) {
  const double v = NeedNumber(object, key);
  if (v < 1 || v != std::floor(v))
    Bad(std::string("config field is not a positive integer: ") + key);
  return static_cast<std::size_t>(v);
}

float Bf16ToFloat(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16U;
  float value;
  std::memcpy(&value, &wide, sizeof value);
  return value;
}

// Worker threads of Linear (SetReferenceThreads). One by default.
unsigned g_threads = 1;

// y[r][o] = sum_i x[r][i] * w[o][i] (nn.Linear without bias), double
// accumulation. Every output is one sequential sum over i whatever the thread
// count, so the result does not depend on it. The loop order (output row
// outside, input row inside) streams each weight row once for all input rows.
void Linear(const float* x, std::size_t rows, std::size_t in, const float* w,
            std::size_t out, float* y) {
  const auto range = [&](std::size_t o_begin, std::size_t o_end) {
    for (std::size_t o = o_begin; o < o_end; ++o) {
      const float* wo = w + o * in;
      for (std::size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * in;
        double sum = 0.0;
        for (std::size_t i = 0; i < in; ++i)
          sum += static_cast<double>(xr[i]) * static_cast<double>(wo[i]);
        y[r * out + o] = static_cast<float>(sum);
      }
    }
  };
  const std::size_t threads =
      std::min<std::size_t>(g_threads, std::max<std::size_t>(out / 64, 1));
  if (threads <= 1) {
    range(0, out);
    return;
  }
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < threads; ++t)
    pool.emplace_back(range, out * t / threads, out * (t + 1) / threads);
  for (auto& t : pool)
    t.join();
}

double MeanSquare(const float* x, std::size_t n) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  return sum / static_cast<double>(n);
}

// Weightless RMS norm (MuseGlimmerRMSNorm with_scale=False, :102-120):
// x * (mean(x^2) + eps)^-0.5.
void RmsNormPlain(const float* x, std::size_t n, double eps, float* y) {
  const double scale = std::pow(MeanSquare(x, n) + eps, -0.5);
  for (std::size_t i = 0; i < n; ++i)
    y[i] = static_cast<float>(static_cast<double>(x[i]) * scale);
}

// Final norm (MuseGlimmerRMSNorm with scale): plain `* weight`.
void RmsNormWeighted(const float* x, const float* w, std::size_t n, double eps,
                     float* y) {
  const double scale = std::pow(MeanSquare(x, n) + eps, -0.5);
  for (std::size_t i = 0; i < n; ++i)
    y[i] = static_cast<float>(static_cast<double>(x[i]) * scale *
                              static_cast<double>(w[i]));
}

// Centered norm (MuseGlimmerTextCenteredRMSNorm, :123-140):
// x * rsqrt(mean(x^2) + eps) * (1 + w).
void RmsNormCentered(const float* x, const float* w, std::size_t n, double eps,
                     float* y) {
  const double scale = 1.0 / std::sqrt(MeanSquare(x, n) + eps);
  for (std::size_t i = 0; i < n; ++i)
    y[i] = static_cast<float>(static_cast<double>(x[i]) * scale *
                              (1.0 + static_cast<double>(w[i])));
}

double Sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}
double Silu(double x) {
  return x * Sigmoid(x);
}

}  // namespace

bool AttendsTo(LayerKind kind, std::size_t window, std::size_t q,
               std::size_t k) {
  if (k > q)
    return false;
  if (kind == LayerKind::kFull)
    return true;
  return k + window > q;  // k > q - window, without unsigned underflow
}

ReferenceConfig ReadReferenceConfig(const std::filesystem::path& model_dir) {
  const auto root = ReadJson(model_dir / "config.json");
  const auto* text = root.find("text_config");
  if (!text || !text->is_object())
    Bad("config.json has no text_config");
  ReferenceConfig c;
  c.layers = NeedSize(*text, "num_hidden_layers");
  c.hidden = NeedSize(*text, "hidden_size");
  c.heads = NeedSize(*text, "num_attention_heads");
  c.kv_heads = NeedSize(*text, "num_key_value_heads");
  c.head_dim = NeedSize(*text, "head_dim");
  c.mlp = NeedSize(*text, "intermediate_size");
  c.vocab = NeedSize(*text, "vocab_size");
  c.window = NeedSize(*text, "sliding_window");
  c.max_positions = NeedSize(*text, "max_position_embeddings");
  c.rms_eps = NeedNumber(*text, "rms_norm_eps");
  c.post_norm_eps = NeedNumber(*text, "post_norm_eps");
  c.qk_scale_factor = NeedNumber(*text, "qk_scale_factor");
  c.output_multiplier = NeedNumber(*text, "output_multiplier");
  c.softcap = NeedNumber(*text, "final_logit_softcapping");
  c.rope_theta = NeedNumber(Need(*text, "rope_parameters"), "rope_theta");
  const auto& act = Need(*text, "hidden_activation");
  if (!act.is_string() || act.str() != "silu")
    Bad("hidden_activation must be silu");
  const auto& types = Need(*text, "layer_types");
  const auto& thetas = Need(*text, "layer_rope_theta");
  if (!types.is_array() || types.size() != c.layers || !thetas.is_array() ||
      thetas.size() != c.layers)
    Bad("layer_types and layer_rope_theta must list every layer");
  for (std::size_t i = 0; i < c.layers; ++i) {
    const auto& t = types.items()[i];
    if (!t.is_string() ||
        (t.str() != "sliding_attention" && t.str() != "full_attention"))
      Bad("unknown layer type");
    c.kinds.push_back(t.str() == "full_attention" ? LayerKind::kFull
                                                  : LayerKind::kSliding);
    if (!thetas.items()[i].is_number())
      Bad("layer_rope_theta entry is not a number");
    c.layer_rope_theta.push_back(thetas.items()[i].as_double());
  }
  if (c.heads % c.kv_heads != 0 || c.head_dim % 2 != 0)
    Bad("inconsistent head layout");
  if (c.softcap <= 0 || c.rope_theta <= 0)
    Bad("softcap and rope_theta must be positive");
  return c;
}

std::map<std::string, LoadedTensor> ReadSmallSafetensors(
    const std::filesystem::path& file) {
  std::ifstream input(file, std::ios::binary);
  if (!input)
    Bad("cannot open " + file.string());
  const std::vector<char> raw((std::istreambuf_iterator<char>(input)), {});
  if (raw.size() > (64U << 20U))
    Bad("not a small safetensors file: " + file.string());
  const auto header = gufo::safetensors::Parse(
      std::as_bytes(std::span(raw.data(), raw.size())));
  std::map<std::string, LoadedTensor> result;
  for (const auto& t : header.tensors) {
    LoadedTensor out;
    out.shape = t.shape;
    std::uint64_t count = 1;
    for (const auto d : t.shape)
      count *= d;
    const char* base = raw.data() + header.payload_offset + t.begin;
    using gufo::safetensors::Dtype;
    switch (t.dtype) {
      case Dtype::kF32:
        out.f32.resize(count);
        std::memcpy(out.f32.data(), base, count * 4);
        break;
      case Dtype::kBF16:
        out.f32.resize(count);
        for (std::uint64_t i = 0; i < count; ++i) {
          std::uint16_t bits;
          std::memcpy(&bits, base + 2 * i, 2);
          out.f32[i] = Bf16ToFloat(bits);
        }
        break;
      case Dtype::kI64:
        out.i64.resize(count);
        std::memcpy(out.i64.data(), base, count * 8);
        break;
      case Dtype::kU8:
        out.u8.assign(reinterpret_cast<const std::uint8_t*>(base),
                      reinterpret_cast<const std::uint8_t*>(base) + count);
        break;
      default:
        Bad("unsupported dtype in " + t.name);
    }
    result.emplace(t.name, std::move(out));
  }
  return result;
}

struct ReferenceEngine::Impl {
  ReferenceConfig cfg;
  ReferenceFaults faults;
  std::vector<float> embed, lm_head, final_norm;
  std::vector<LayerWeights> layers;
  std::vector<float> inv_freq;  // [head_dim / 2]

  // Per layer: K (post norm, post RoPE) and V, [length][kv_width].
  std::vector<std::vector<float>> k_cache, v_cache;
  std::vector<float> logits;  // [length][vocab], final logits per position
  std::size_t length = 0;
  std::size_t append_start = 0, append_rows = 0;

  std::size_t kv_width() const { return cfg.kv_heads * cfg.head_dim; }
  std::size_t q_width() const { return cfg.heads * cfg.head_dim; }
  std::size_t window() const {
    const long long w =
        static_cast<long long>(cfg.window) + faults.window_delta;
    return static_cast<std::size_t>(std::max<long long>(w, 0));
  }

  // Final norm, head, multiplier, softcap for one row.
  void Head(const float* x, float* out) const {
    std::vector<float> normed(cfg.hidden);
    RmsNormWeighted(x, final_norm.data(), cfg.hidden, cfg.rms_eps,
                    normed.data());
    Linear(normed.data(), 1, cfg.hidden, lm_head.data(), cfg.vocab, out);
    for (std::size_t v = 0; v < cfg.vocab; ++v) {
      float value = out[v] * static_cast<float>(cfg.output_multiplier);
      if (!faults.drop_softcap) {
        const float cap = static_cast<float>(cfg.softcap);
        // llama.cpp scales by 1/cap, tanh, scales by cap
        // (muse-glimmer.cpp:190-192).
        value = cfg.graph == ReferenceGraph::kGguf
                    ? std::tanh(value * (1.0F / cap)) * cap
                    : std::tanh(value / cap) * cap;
      }
      out[v] = value;
    }
  }

  std::vector<float> Embed(std::int32_t id) const {
    std::vector<float> row(
        embed.begin() + static_cast<std::ptrdiff_t>(id * cfg.hidden),
        embed.begin() + static_cast<std::ptrdiff_t>((id + 1) * cfg.hidden));
    if (!faults.drop_embed_norm) {
      std::vector<float> normed(cfg.hidden);
      RmsNormPlain(row.data(), cfg.hidden, cfg.rms_eps, normed.data());
      row = std::move(normed);
    }
    return row;
  }

  // Rotate one head vector in place at absolute position `pos`
  // (rotate_half convention: pairs (i, i + head_dim / 2); float32 angles).
  void Rope(float* head, std::size_t pos) const {
    const std::size_t half = cfg.head_dim / 2;
    std::vector<float> src(head, head + cfg.head_dim);
    for (std::size_t i = 0; i < half; ++i) {
      const float angle = static_cast<float>(pos) * inv_freq[i];
      const float c = std::cos(angle), s = std::sin(angle);
      head[i] = src[i] * c - src[i + half] * s;
      head[i + half] = src[i + half] * c + src[i] * s;
    }
  }

  // RoPE of llama.cpp's LLAMA_ROPE_TYPE_NORM on one head vector in place:
  // consecutive pairs (2i, 2i + 1); the angle starts at the position and is
  // multiplied by powf(freq_base, -2 / n_dims) once per pair, in float,
  // exactly as ggml_rope_cache_init does (ggml-cpu/ops.cpp:6274-6288), then
  // x0' = x0 cos - x1 sin, x1' = x0 sin + x1 cos (ops.cpp:6360-6377).
  void RopeNorm(float* head, std::size_t pos) const {
    const std::size_t n = cfg.head_dim;
    const float theta_scale = std::pow(static_cast<float>(cfg.rope_theta),
                                       -2.0F / static_cast<float>(n));
    float theta = static_cast<float>(pos);
    for (std::size_t i0 = 0; i0 < n; i0 += 2) {
      const float c = std::cos(theta), s = std::sin(theta);
      const float x0 = head[i0], x1 = head[i0 + 1];
      head[i0] = x0 * c - x1 * s;
      head[i0 + 1] = x0 * s + x1 * c;
      theta *= theta_scale;
    }
  }

  // One decoder layer of the GGUF graph (llama.cpp b11719
  // src/models/muse-glimmer.cpp:78-175; docs/MODEL-CONTRACTS.md).
  void LayerGguf(std::size_t l, std::size_t rows, std::size_t first_pos,
                 float* x) {
    const auto& w = layers[l];
    const std::size_t H = cfg.hidden, hd = cfg.head_dim;
    const std::size_t qw = q_width(), kw = kv_width();
    const double eps = cfg.rms_eps;
    const double post_eps =
        faults.post_norm_eps >= 0 ? faults.post_norm_eps : cfg.post_norm_eps;
    const bool rope = cfg.layer_rope_theta[l] != 0.0 || faults.rope_on_nope;

    // attn_norm: ggml_rms_norm(eps) * weight (:91).
    std::vector<float> normed(rows * H), q(rows * qw), k(rows * kw),
        v(rows * kw), gate(rows * qw);
    for (std::size_t r = 0; r < rows; ++r)
      RmsNormWeighted(x + r * H, w.input_norm.data(), H, eps,
                      normed.data() + r * H);
    Linear(normed.data(), rows, H, w.q.data(), qw, q.data());
    Linear(normed.data(), rows, H, w.k.data(), kw, k.data());
    Linear(normed.data(), rows, H, w.v.data(), kw, v.data());
    if (!faults.drop_gate)
      Linear(normed.data(), rows, H, w.gate.data(), qw, gate.data());  // :102

    // QK norm with the stored weights (:107-108), then RoPE on the sliding
    // layers only (:88, :112-124). No separate qk_scale_factor: the
    // converter folded it into attn_q_norm.
    std::vector<float> tmp(hd);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t h = 0; h < cfg.heads; ++h) {
        float* head = q.data() + r * qw + h * hd;
        RmsNormWeighted(head, w.q_norm.data(), hd, eps, tmp.data());
        if (faults.ignore_q_norm_weight)
          RmsNormPlain(head, hd, eps, tmp.data());
        std::copy(tmp.begin(), tmp.end(), head);
        if (rope)
          RopeNorm(head, first_pos + r);
      }
      for (std::size_t h = 0; h < cfg.kv_heads; ++h) {
        float* head = k.data() + r * kw + h * hd;
        RmsNormWeighted(head, w.k_norm.data(), hd, eps, tmp.data());
        std::copy(tmp.begin(), tmp.end(), head);
        if (rope)
          RopeNorm(head, first_pos + r);
      }
    }
    k_cache[l].insert(k_cache[l].end(), k.begin(), k.end());
    v_cache[l].insert(v_cache[l].end(), v.begin(), v.end());

    // Attention: scores * 1/sqrt(head_dim) (:76, :127-129), sliding mask
    // is_masked_swa STANDARD (llama-hparams.h:512), softmax, @ V.
    const float kq_scale = 1.0F / std::sqrt(static_cast<float>(hd));
    const std::size_t group = cfg.heads / cfg.kv_heads;
    std::vector<float> attn(rows * qw, 0.0F);
    std::vector<double> p;
    for (std::size_t r = 0; r < rows; ++r) {
      const std::size_t pos = first_pos + r;
      for (std::size_t h = 0; h < cfg.heads; ++h) {
        const std::size_t kvh = h / group;
        const float* qh = q.data() + r * qw + h * hd;
        p.assign(pos + 1, 0.0);
        double maxv = -1e300;
        for (std::size_t t = 0; t <= pos; ++t) {
          if (!AttendsTo(cfg.kinds[l], window(), pos, t))
            continue;
          const float* kh = k_cache[l].data() + t * kw + kvh * hd;
          double dot = 0.0;
          for (std::size_t i = 0; i < hd; ++i)
            dot += static_cast<double>(qh[i]) * static_cast<double>(kh[i]);
          p[t] = dot * static_cast<double>(kq_scale);
          maxv = std::max(maxv, p[t]);
        }
        double sum = 0.0;
        for (std::size_t t = 0; t <= pos; ++t) {
          if (!AttendsTo(cfg.kinds[l], window(), pos, t)) {
            p[t] = 0.0;
            continue;
          }
          p[t] = std::exp(p[t] - maxv);
          sum += p[t];
        }
        for (std::size_t i = 0; i < hd; ++i) {
          double acc = 0.0;
          for (std::size_t t = 0; t <= pos; ++t)
            if (p[t] != 0.0)
              acc += p[t] / sum *
                     static_cast<double>(v_cache[l][t * kw + kvh * hd + i]);
          attn[r * qw + h * hd + i] = static_cast<float>(acc);
        }
      }
    }
    // attn * sigmoid(gate) before the output projection (:132-134).
    if (!faults.drop_gate)
      for (std::size_t i = 0; i < attn.size(); ++i)
        attn[i] =
            static_cast<float>(static_cast<double>(attn[i]) * Sigmoid(gate[i]));
    std::vector<float> o(rows * H), post(H);
    Linear(attn.data(), rows, qw, w.o.data(), H, o.data());
    // ggml_rms_norm(1e-8) * attn_post_norm, then the residual add (:141-150).
    for (std::size_t r = 0; r < rows; ++r) {
      RmsNormWeighted(o.data() + r * H, w.post_attn_norm.data(), H, post_eps,
                      post.data());
      for (std::size_t i = 0; i < H; ++i)
        x[r * H + i] += post[i];
    }

    // ffn_norm, SwiGLU (silu(gate) * up) -> down, post norm, residual
    // (:154-170).
    std::vector<float> g(rows * cfg.mlp), u(rows * cfg.mlp), m(rows * cfg.mlp),
        d(rows * H);
    for (std::size_t r = 0; r < rows; ++r)
      RmsNormWeighted(x + r * H, w.pre_ff_norm.data(), H, eps,
                      normed.data() + r * H);
    Linear(normed.data(), rows, H, w.mlp_gate.data(), cfg.mlp, g.data());
    Linear(normed.data(), rows, H, w.mlp_up.data(), cfg.mlp, u.data());
    for (std::size_t i = 0; i < m.size(); ++i)
      m[i] = static_cast<float>(Silu(g[i]) * static_cast<double>(u[i]));
    Linear(m.data(), rows, cfg.mlp, w.mlp_down.data(), H, d.data());
    for (std::size_t r = 0; r < rows; ++r) {
      RmsNormWeighted(d.data() + r * H, w.post_ff_norm.data(), H, post_eps,
                      post.data());
      for (std::size_t i = 0; i < H; ++i)
        x[r * H + i] += post[i];
    }
  }

  void Layer(std::size_t l, std::size_t rows, std::size_t first_pos, float* x) {
    if (cfg.graph == ReferenceGraph::kGguf)
      return LayerGguf(l, rows, first_pos, x);
    const auto& w = layers[l];
    const std::size_t H = cfg.hidden, hd = cfg.head_dim;
    const std::size_t qw = q_width(), kw = kv_width();
    const double post_eps =
        faults.post_norm_eps >= 0 ? faults.post_norm_eps : cfg.post_norm_eps;
    const bool rope = cfg.layer_rope_theta[l] != 0.0 || faults.rope_on_nope;

    std::vector<float> normed(rows * H), q(rows * qw), k(rows * kw),
        v(rows * kw);
    for (std::size_t r = 0; r < rows; ++r)
      RmsNormCentered(x + r * H, w.input_norm.data(), H, cfg.rms_eps,
                      normed.data() + r * H);
    Linear(normed.data(), rows, H, w.q.data(), qw, q.data());
    Linear(normed.data(), rows, H, w.k.data(), kw, k.data());
    Linear(normed.data(), rows, H, w.v.data(), kw, v.data());
    std::vector<float> gate;
    if (!faults.drop_gate) {
      gate.resize(rows * qw);
      Linear(normed.data(), rows, H, w.gate.data(), qw, gate.data());
    }

    // QK norm over head_dim (weightless, eps rms_eps), then q * scale, then
    // RoPE where the layer has position information (:339-348).
    const float qscale =
        faults.drop_qk_scale ? 1.0F : static_cast<float>(cfg.qk_scale_factor);
    std::vector<float> tmp(hd);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t h = 0; h < cfg.heads; ++h) {
        float* head = q.data() + r * qw + h * hd;
        RmsNormPlain(head, hd, cfg.rms_eps, tmp.data());
        for (std::size_t i = 0; i < hd; ++i)
          head[i] = tmp[i] * qscale;
        if (rope)
          Rope(head, first_pos + r);
      }
      for (std::size_t h = 0; h < cfg.kv_heads; ++h) {
        float* head = k.data() + r * kw + h * hd;
        RmsNormPlain(head, hd, cfg.rms_eps, tmp.data());
        std::copy(tmp.begin(), tmp.end(), head);
        if (rope)
          Rope(head, first_pos + r);
      }
    }
    k_cache[l].insert(k_cache[l].end(), k.begin(), k.end());
    v_cache[l].insert(v_cache[l].end(), v.begin(), v.end());

    // Attention over the cache: scores * head_dim^-0.5, mask, softmax, @ V.
    const double scaling = std::pow(static_cast<double>(hd), -0.5);
    const std::size_t group = cfg.heads / cfg.kv_heads;
    std::vector<float> attn(rows * qw, 0.0F);
    std::vector<double> p;
    for (std::size_t r = 0; r < rows; ++r) {
      const std::size_t pos = first_pos + r;
      for (std::size_t h = 0; h < cfg.heads; ++h) {
        const std::size_t kvh = h / group;
        const float* qh = q.data() + r * qw + h * hd;
        p.assign(pos + 1, 0.0);
        double maxv = -1e300;
        for (std::size_t t = 0; t <= pos; ++t) {
          if (!AttendsTo(cfg.kinds[l], window(), pos, t))
            continue;
          const float* kh = k_cache[l].data() + t * kw + kvh * hd;
          double dot = 0.0;
          for (std::size_t i = 0; i < hd; ++i)
            dot += static_cast<double>(qh[i]) * static_cast<double>(kh[i]);
          p[t] = dot * scaling;
          maxv = std::max(maxv, p[t]);
        }
        double sum = 0.0;
        for (std::size_t t = 0; t <= pos; ++t) {
          if (!AttendsTo(cfg.kinds[l], window(), pos, t)) {
            p[t] = 0.0;
            continue;
          }
          p[t] = std::exp(p[t] - maxv);
          sum += p[t];
        }
        for (std::size_t i = 0; i < hd; ++i) {
          double acc = 0.0;
          for (std::size_t t = 0; t <= pos; ++t)
            if (p[t] != 0.0)
              acc += p[t] / sum *
                     static_cast<double>(v_cache[l][t * kw + kvh * hd + i]);
          attn[r * qw + h * hd + i] = static_cast<float>(acc);
        }
      }
    }
    // Gate before o_proj: attn * sigmoid(gate_proj(normed input)) (:361-362).
    if (!faults.drop_gate)
      for (std::size_t i = 0; i < attn.size(); ++i)
        attn[i] =
            static_cast<float>(static_cast<double>(attn[i]) * Sigmoid(gate[i]));
    std::vector<float> o(rows * H), post(H);
    Linear(attn.data(), rows, qw, w.o.data(), H, o.data());
    for (std::size_t r = 0; r < rows; ++r) {
      RmsNormCentered(o.data() + r * H, w.post_attn_norm.data(), H, post_eps,
                      post.data());
      for (std::size_t i = 0; i < H; ++i)
        x[r * H + i] += post[i];
    }

    // MLP: down(silu(gate(x)) * up(x)) between pre and post norms.
    std::vector<float> g(rows * cfg.mlp), u(rows * cfg.mlp), m(rows * cfg.mlp),
        d(rows * H);
    for (std::size_t r = 0; r < rows; ++r)
      RmsNormCentered(x + r * H, w.pre_ff_norm.data(), H, cfg.rms_eps,
                      normed.data() + r * H);
    Linear(normed.data(), rows, H, w.mlp_gate.data(), cfg.mlp, g.data());
    Linear(normed.data(), rows, H, w.mlp_up.data(), cfg.mlp, u.data());
    for (std::size_t i = 0; i < m.size(); ++i)
      m[i] = static_cast<float>(Silu(g[i]) * static_cast<double>(u[i]));
    Linear(m.data(), rows, cfg.mlp, w.mlp_down.data(), H, d.data());
    for (std::size_t r = 0; r < rows; ++r) {
      RmsNormCentered(d.data() + r * H, w.post_ff_norm.data(), H, post_eps,
                      post.data());
      for (std::size_t i = 0; i < H; ++i)
        x[r * H + i] += post[i];
    }
  }
};

void SetReferenceThreads(unsigned threads) {
  g_threads = std::max(threads, 1U);
}

std::vector<float> ReferenceEmbedRow(const ReferenceConfig& config,
                                     const float* raw) {
  std::vector<float> out(config.hidden);
  RmsNormPlain(raw, config.hidden, config.rms_eps, out.data());
  return out;
}

void RunGgufLayer(const ReferenceConfig& config, std::size_t layer,
                  LayerWeights& weights, std::size_t rows, float* x) {
  if (config.graph != ReferenceGraph::kGguf || layer >= config.layers)
    Bad("RunGgufLayer needs a GGUF-graph config and a layer of the model");
  Impl impl;
  impl.cfg = config;
  impl.layers.resize(layer + 1);
  impl.k_cache.resize(layer + 1);
  impl.v_cache.resize(layer + 1);
  std::swap(impl.layers[layer], weights);
  try {
    impl.LayerGguf(layer, rows, 0, x);
  } catch (...) {
    std::swap(impl.layers[layer], weights);
    throw;
  }
  std::swap(impl.layers[layer], weights);
}

ReferenceEngine::ReferenceEngine(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
ReferenceEngine::~ReferenceEngine() = default;

std::unique_ptr<ReferenceEngine> ReferenceEngine::Load(
    const std::filesystem::path& model_dir, const ReferenceFaults& faults) {
  const auto c = ReadReferenceConfig(model_dir);
  auto tensors = ReadSmallSafetensors(model_dir / "model.safetensors");
  auto take = [&](Role role, int layer, std::vector<std::uint64_t> shape) {
    const auto name = TensorName(role, layer);
    auto it = tensors.find(name);
    if (it == tensors.end())
      Bad("tensor missing: " + name);
    if (it->second.shape != shape || it->second.f32.empty())
      Bad("tensor has the wrong shape or type: " + name);
    return std::move(it->second.f32);
  };
  const std::uint64_t H = c.hidden, qw = c.heads * c.head_dim,
                      kw = c.kv_heads * c.head_dim;
  ReferenceWeights weights;
  weights.embed = take(Role::kEmbedTokens, -1, {c.vocab, H});
  weights.final_norm = take(Role::kFinalNorm, -1, {H});
  weights.lm_head = take(Role::kLmHead, -1, {c.vocab, H});
  for (std::size_t l = 0; l < c.layers; ++l) {
    const int i = static_cast<int>(l);
    LayerWeights w;
    w.input_norm = take(Role::kInputNorm, i, {H});
    w.q = take(Role::kQProj, i, {qw, H});
    w.k = take(Role::kKProj, i, {kw, H});
    w.v = take(Role::kVProj, i, {kw, H});
    w.gate = take(Role::kAttnGate, i, {qw, H});
    w.o = take(Role::kOProj, i, {H, qw});
    w.post_attn_norm = take(Role::kPostAttnNorm, i, {H});
    w.pre_ff_norm = take(Role::kPreFfNorm, i, {H});
    w.mlp_gate = take(Role::kGateProj, i, {c.mlp, H});
    w.mlp_up = take(Role::kUpProj, i, {c.mlp, H});
    w.mlp_down = take(Role::kDownProj, i, {H, c.mlp});
    w.post_ff_norm = take(Role::kPostFfNorm, i, {H});
    weights.layers.push_back(std::move(w));
  }
  return Create(c, std::move(weights), faults);
}

std::unique_ptr<ReferenceEngine> ReferenceEngine::Create(
    const ReferenceConfig& config, ReferenceWeights weights,
    const ReferenceFaults& faults) {
  auto impl = std::make_unique<Impl>();
  impl->cfg = config;
  impl->faults = faults;
  const auto& c = impl->cfg;
  const std::uint64_t params =
      2ULL * c.vocab * c.hidden +
      c.layers *
          (2ULL * c.hidden * c.heads * c.head_dim * 2 +
           2ULL * c.hidden * c.kv_heads * c.head_dim + 3ULL * c.hidden * c.mlp);
  if (params > 50'000'000ULL)
    Bad("model too large for the test reference (" + std::to_string(params) +
        " parameters)");
  if (c.kinds.size() != c.layers || c.layer_rope_theta.size() != c.layers)
    Bad("layer kinds and rope thetas must list every layer");

  const std::size_t H = c.hidden, qw = c.heads * c.head_dim,
                    kw = c.kv_heads * c.head_dim;
  const bool gguf = c.graph == ReferenceGraph::kGguf;
  const auto check = [](const std::vector<float>& v, std::size_t n,
                        const char* what) {
    if (v.size() != n)
      Bad(std::string("weight has the wrong size: ") + what);
  };
  check(weights.embed, c.vocab * H, "embed");
  check(weights.final_norm, H, "final_norm");
  check(weights.lm_head, c.vocab * H, "lm_head");
  if (weights.layers.size() != c.layers)
    Bad("weights must list every layer");
  for (const auto& w : weights.layers) {
    check(w.input_norm, H, "input_norm");
    check(w.q, qw * H, "q");
    check(w.k, kw * H, "k");
    check(w.v, kw * H, "v");
    check(w.gate, qw * H, "gate");
    check(w.o, H * qw, "o");
    check(w.post_attn_norm, H, "post_attn_norm");
    check(w.pre_ff_norm, H, "pre_ff_norm");
    check(w.mlp_gate, c.mlp * H, "mlp_gate");
    check(w.mlp_up, c.mlp * H, "mlp_up");
    check(w.mlp_down, H * c.mlp, "mlp_down");
    check(w.post_ff_norm, H, "post_ff_norm");
    if (gguf) {
      check(w.q_norm, c.head_dim, "q_norm");
      check(w.k_norm, c.head_dim, "k_norm");
    }
  }
  impl->embed = std::move(weights.embed);
  impl->final_norm = std::move(weights.final_norm);
  impl->lm_head = std::move(weights.lm_head);
  impl->layers = std::move(weights.layers);
  // inv_freq = 1 / theta^(2i / head_dim), float32 (rope_theta of the config).
  // The GGUF graph builds its own angles (RopeNorm).
  for (std::size_t i = 0; i < c.head_dim / 2; ++i)
    impl->inv_freq.push_back(static_cast<float>(
        1.0 / std::pow(c.rope_theta, static_cast<double>(2 * i) /
                                         static_cast<double>(c.head_dim))));
  impl->k_cache.resize(c.layers);
  impl->v_cache.resize(c.layers);
  return std::unique_ptr<ReferenceEngine>(new ReferenceEngine(std::move(impl)));
}

const ReferenceConfig& ReferenceEngine::config() const {
  return impl_->cfg;
}

std::vector<float> ReferenceEngine::EmbeddingRow(std::int32_t id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= impl_->cfg.vocab)
    throw std::invalid_argument("token id outside the vocabulary");
  return impl_->Embed(id);
}

void ReferenceEngine::Reset() {
  Truncate(0);
}

void ReferenceEngine::Truncate(std::size_t n) {
  auto& s = *impl_;
  if (n > s.length)
    throw std::invalid_argument("truncate beyond the current length");
  for (std::size_t l = 0; l < s.cfg.layers; ++l) {
    s.k_cache[l].resize(n * s.kv_width());
    s.v_cache[l].resize(n * s.kv_width());
  }
  s.logits.resize(n * s.cfg.vocab);
  s.length = n;
  s.append_start = std::min(s.append_start, n);
  s.append_rows = std::min(s.append_rows, n - s.append_start);
}

void ReferenceEngine::Append(std::span<const std::int32_t> ids,
                             const AppendOptions& options, TapOutput* taps) {
  auto& s = *impl_;
  const auto& c = s.cfg;
  const std::size_t rows = ids.size();
  if (s.length + rows > c.max_positions)
    throw std::length_error("append beyond the context limit");
  for (const auto id : ids)
    if (id < 0 || static_cast<std::size_t>(id) >= c.vocab)
      throw std::invalid_argument("token id outside the vocabulary");
  for (const auto& o : options.overrides)
    if (o.index >= rows || o.row.size() != c.hidden)
      throw std::invalid_argument("bad embedding override");
  if (options.taps.Any() && !taps)
    throw std::invalid_argument("taps requested without an output");
  if (options.taps.Any() && c.layers < 64 &&
      (options.taps.layer_mask >> c.layers) != 0)
    throw std::invalid_argument("tap mask names a layer the model lacks");
  if (rows == 0)
    return;

  const std::size_t H = c.hidden;
  std::vector<float> x(rows * H);
  for (std::size_t r = 0; r < rows; ++r) {
    const auto row = s.Embed(ids[r]);
    std::copy(row.begin(), row.end(),
              x.begin() + static_cast<std::ptrdiff_t>(r * H));
  }
  // Overrides replace the row after the embedding norm (HF: masked_scatter
  // into the normed inputs_embeds, MuseGlimmerModel.forward).
  for (const auto& o : options.overrides)
    std::copy(o.row.begin(), o.row.end(),
              x.begin() + static_cast<std::ptrdiff_t>(o.index * H));

  if (taps) {
    taps->rows = options.taps.rows == TapRows::kLast ? 1 : rows;
    taps->hidden = H;
    taps->layers.clear();
  }
  const std::size_t first = s.length;
  for (std::size_t l = 0; l < c.layers; ++l) {
    s.Layer(l, rows, first, x.data());
    if (options.taps.Wants(l)) {
      TapLayer t;
      t.layer = l;
      const std::size_t from =
          options.taps.rows == TapRows::kLast ? rows - 1 : 0;
      t.values.assign(x.begin() + static_cast<std::ptrdiff_t>(from * H),
                      x.end());
      taps->layers.push_back(std::move(t));
    }
  }
  s.logits.resize((first + rows) * c.vocab);
  for (std::size_t r = 0; r < rows; ++r)
    s.Head(x.data() + r * H, s.logits.data() + (first + r) * c.vocab);
  s.length = first + rows;
  s.append_start = first;
  s.append_rows = rows;
}

std::vector<float> ReferenceEngine::LastLogits() {
  auto& s = *impl_;
  if (s.length == 0)
    throw std::logic_error("no position appended");
  const auto* last = s.logits.data() + (s.length - 1) * s.cfg.vocab;
  return {last, last + s.cfg.vocab};
}

std::vector<float> ReferenceEngine::AllLogits() {
  auto& s = *impl_;
  const auto* from = s.logits.data() + s.append_start * s.cfg.vocab;
  return {from, from + s.append_rows * s.cfg.vocab};
}

std::vector<std::vector<TopEntry>> ReferenceEngine::HeadReadout(
    std::span<const float> rows, std::size_t count, std::size_t k) {
  const auto& s = *impl_;
  if (rows.size() != count * s.cfg.hidden)
    throw std::invalid_argument("readout rows have the wrong size");
  std::vector<std::vector<TopEntry>> result;
  std::vector<float> logits(s.cfg.vocab);
  for (std::size_t r = 0; r < count; ++r) {
    s.Head(rows.data() + r * s.cfg.hidden, logits.data());
    const double maxv = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const float v : logits)
      sum += std::exp(static_cast<double>(v) - maxv);
    std::vector<std::int32_t> order(s.cfg.vocab);
    std::iota(order.begin(), order.end(), 0);
    const std::size_t top = std::min(k, order.size());
    std::partial_sort(
        order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top),
        order.end(), [&](std::int32_t a, std::int32_t b) {
          return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
        });
    std::vector<TopEntry> entries;
    for (std::size_t i = 0; i < top; ++i)
      entries.push_back(
          {order[i],
           static_cast<float>(
               std::exp(static_cast<double>(logits[order[i]]) - maxv) / sum)});
    result.push_back(std::move(entries));
  }
  return result;
}

std::vector<float> ReferenceEngine::EmbedRows(std::span<const TokenId> ids) {
  const auto& s = *impl_;
  std::vector<float> rows;
  rows.reserve(ids.size() * s.cfg.hidden);
  for (const auto id : ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= s.cfg.vocab)
      throw std::invalid_argument("token id outside the vocabulary");
    const auto row = s.Embed(id);
    rows.insert(rows.end(), row.begin(), row.end());
  }
  return rows;
}

std::vector<TokenId> ReferenceEngine::HeadArgmax(
    std::span<const float> normed_rows, std::size_t n_rows) {
  const auto& s = *impl_;
  if (normed_rows.size() != n_rows * s.cfg.hidden)
    throw std::invalid_argument("head rows have the wrong size");
  std::vector<TokenId> ids;
  std::vector<float> logits(s.cfg.vocab);
  for (std::size_t r = 0; r < n_rows; ++r) {
    Linear(normed_rows.data() + r * s.cfg.hidden, 1, s.cfg.hidden,
           s.lm_head.data(), s.cfg.vocab, logits.data());
    ids.push_back(static_cast<TokenId>(
        std::max_element(logits.begin(), logits.end()) - logits.begin()));
  }
  return ids;
}

std::size_t ReferenceEngine::ContextLimit() const {
  return impl_->cfg.max_positions;
}
std::size_t ReferenceEngine::Length() const {
  return impl_->length;
}

}  // namespace muse_glimmer
