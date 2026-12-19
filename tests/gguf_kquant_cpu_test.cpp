// muse_glimmer.gguf_kquant_cpu (CPU, own work, MIT): the vendored K-quant
// decode and the vendored kernels' arithmetic order, on the host.
//
// Three dequantizers must agree bit for bit on every element:
//   spec    a transcription of llama.cpp b11719 ggml/src/ggml-quants.c
//           (dequantize_row_q8_0 :553-566, get_scale_min_k4 :880-887,
//           dequantize_row_q4_K :1530-1551, dequantize_row_q5_K :1732-1755,
//           dequantize_row_q6_K :1940-1969; MIT), written here;
//   oracle  the vendored test-only Gufo ggml_dequant.cpp;
//   decode  the device decode the kernels run (quant_blocks.hpp
//           DecodeQuantSub16, both scale spellings), compiled for the host.
// Then two host mirrors of the device dot products, one written from the
// sixteen-row batch kernel (small_batch_gemm.hpp: lane l owns sub-blocks l,
// l + 32, ...; per sub-block a sequential 16-term dot and activation sum;
// scale * dot - offset * sum; the descending butterfly) and one from the
// GEMV (quant_ops.hpp QuantWarpSub16Dot), must give the same bits as each
// other and lie within 2e-6 (relative L2) of a double-precision product of
// the exact weights. FMA contraction is off in this file, so the mirrors
// show the order, not the device's contraction (the device comparison is
// muse_glimmer.gpu.q4_kernels).
//
// Package M4 (verify): a third mirror walks the kernel's whole loop nest for
// a given block shape (staging per tile stage with the compact permutation,
// lanes and tiles, rows per wave, token steps, the per-phase partials, the
// wave or the column-distributed reduction) over a launch of several blocks.
// For the sixteen-row shape the engine launches and for every narrow shape of
// small_batch_rows_wave64.hpp (widths 4, 5, 8 and 9), every output must have
// the bits of the one-output batch mirror above: the narrow widths keep the
// sixteen-row accumulation order. The launch-width rule
// (gguf_plan::LaunchWidth) and the shape choice (SelectRowsShape) are
// checked too.
//
//   gguf_kquant_cpu_test           hand-built blocks (random and edge cases)
//   gguf_kquant_cpu_test --real    bytes of every (type, shape) class of the
//                                  real GGUF, 64 rows of token_embd and of
//                                  output.weight; exit 77 when neither
//                                  GUFO_MUSE_GLIMMER_GGUF_FILE (the file) nor
//                                  GUFO_MUSE_GLIMMER_GGUF (a directory) is set
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"
#include "tests/support/muse_files_env.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "third_party/gufo-qwen-kernels/ggml_dequant.hpp"
#include "third_party/gufo-qwen-kernels/quant_blocks.hpp"
#include "third_party/gufo-qwen-kernels/small_batch_rows_wave64.hpp"

namespace {
using namespace muse_glimmer;
namespace kq = muse_glimmer::gufo_kernels;
namespace oracle = muse_glimmer::gufo_quant;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

bool SameBits(float a, float b) {
  std::uint32_t x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &b, 4);
  return x == y;
}

// ---- spec: llama.cpp b11719 ggml-quants.c, transcribed on raw bytes -------
namespace spec {

float Half(std::uint16_t h) {
  const int sign = h >> 15, exponent = (h >> 10) & 31, mantissa = h & 1023;
  float magnitude;
  if (exponent == 0)
    magnitude = std::ldexp(static_cast<float>(mantissa), -24);
  else if (exponent == 31)
    magnitude = mantissa ? NAN : INFINITY;
  else
    magnitude = std::ldexp(static_cast<float>(mantissa | 1024), exponent - 25);
  return sign ? -magnitude : magnitude;
}
std::uint16_t U16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}
void ScaleMin(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}
void Q8_0(const std::uint8_t* x, float* y, std::size_t k) {
  for (std::size_t i = 0; i < k / 32; ++i, x += 34) {
    const float d = Half(U16(x));
    for (int j = 0; j < 32; ++j)
      y[i * 32 + j] = static_cast<std::int8_t>(x[2 + j]) * d;
  }
}
void Q4_K(const std::uint8_t* x, float* y, std::size_t k) {
  for (std::size_t i = 0; i < k / 256; ++i, x += 144) {
    const std::uint8_t* q = x + 16;
    const float d = Half(U16(x)), min = Half(U16(x + 2));
    int is = 0;
    std::uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
      ScaleMin(is + 0, x + 4, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      ScaleMin(is + 1, x + 4, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; ++l)
        *y++ = d1 * (q[l] & 0xF) - m1;
      for (int l = 0; l < 32; ++l)
        *y++ = d2 * (q[l] >> 4) - m2;
      q += 32;
      is += 2;
    }
  }
}
void Q5_K(const std::uint8_t* x, float* y, std::size_t k) {
  for (std::size_t i = 0; i < k / 256; ++i, x += 176) {
    const std::uint8_t* ql = x + 48;
    const std::uint8_t* qh = x + 16;
    const float d = Half(U16(x)), min = Half(U16(x + 2));
    int is = 0;
    std::uint8_t sc, m, u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
      ScaleMin(is + 0, x + 4, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      ScaleMin(is + 1, x + 4, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; ++l)
        *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
      for (int l = 0; l < 32; ++l)
        *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
      ql += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}
void Q6_K(const std::uint8_t* x, float* y, std::size_t k) {
  for (std::size_t i = 0; i < k / 256; ++i, x += 210) {
    const float d = Half(U16(x + 208));
    const std::uint8_t* ql = x;
    const std::uint8_t* qh = x + 128;
    const auto* sc = reinterpret_cast<const std::int8_t*>(x + 192);
    for (int n = 0; n < 256; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const auto q1 = static_cast<std::int8_t>(
            ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
        const auto q2 = static_cast<std::int8_t>(
            ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
        const auto q3 = static_cast<std::int8_t>(
            ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
        const auto q4 = static_cast<std::int8_t>(
            ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        y[l + 0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}
void Row(QuantType type, const std::uint8_t* x, float* y, std::size_t k) {
  switch (type) {
    case QuantType::kQ8_0:
      return Q8_0(x, y, k);
    case QuantType::kQ4_K:
      return Q4_K(x, y, k);
    case QuantType::kQ5_K:
      return Q5_K(x, y, k);
    case QuantType::kQ6_K:
      return Q6_K(x, y, k);
    default:
      break;
  }
  throw std::invalid_argument("spec: not a block type");
}

}  // namespace spec

void OracleRow(QuantType type, const std::uint8_t* x, float* y, std::size_t k) {
  switch (type) {
    case QuantType::kQ8_0:
      return oracle::DequantizeQ8_0(x, y, k);
    case QuantType::kQ4_K:
      return oracle::DequantizeQ4_K(x, y, k);
    case QuantType::kQ5_K:
      return oracle::DequantizeQ5_K(x, y, k);
    case QuantType::kQ6_K:
      return oracle::DequantizeQ6_K(x, y, k);
    default:
      break;
  }
  throw std::invalid_argument("oracle: not a block type");
}

kq::GgmlType Kernel(QuantType type) {
  return static_cast<kq::GgmlType>(static_cast<std::uint16_t>(type));
}

// Element `index` of a row through DecodeQuantSub16 with the kernel's
// shared-scale spelling.
float SharedDecode(QuantType type, const std::uint8_t* row, std::size_t i) {
  kq::QuantSub16 sub;
  kq::DecodeQuantSub16<true>(Kernel(type), row, i / 16, sub);
  return (sub.scale * static_cast<float>(sub.q[i % 16])) - sub.offset;
}

// Mirror of SmallBatchKQuantExactFp32GEMMKernel for one output row and one
// token (the instantiation the engine launches: 32 logical lanes, one tile
// per stage, the non-distributed output).
float BatchMirror(QuantType type, const std::uint8_t* row, const float* x,
                  std::size_t k) {
  const auto t = Kernel(type);
  const bool affine = type == QuantType::kQ4_K || type == QuantType::kQ5_K;
  const std::size_t subs = k / 16;
  float lanes[32] = {};
  for (std::size_t tile = 0; tile < subs; tile += 32)
    for (std::size_t lane = 0; lane < 32; ++lane) {
      const std::size_t sub = tile + lane;
      if (sub >= subs)
        continue;
      kq::QuantSub16 d;
      kq::DecodeQuantSub16<true>(t, row, sub, d);
      float total = 0.0F;
      for (int j = 0; j < 16; ++j)
        total += x[sub * 16 + j];
      float dot = 0.0F;
      for (int g = 0; g < 4; ++g)
        for (int j = 0; j < 4; ++j)
          dot += static_cast<float>(d.q[g * 4 + j]) * x[sub * 16 + g * 4 + j];
      if (affine) {
        lanes[lane] += (d.scale * dot) - (d.offset * total);
      } else {
        const float contribution = d.scale * dot;
        lanes[lane] += contribution;
      }
    }
  for (int offset = 16; offset >= 1; offset /= 2) {
    float next[32];
    for (int lane = 0; lane < 32; ++lane)
      next[lane] = lanes[lane] + lanes[lane ^ offset];
    std::memcpy(lanes, next, sizeof lanes);
  }
  return lanes[0];
}

// Mirror of QuantWarpSub16Dot (the K-quant GEMV) and of the Q8_0 branch of
// QuantWarpBlockDot (QuantWarpSub16SymmetricDot since 0.4.0: the sixteen-row
// kernel's sub-block order, the scaled dot rounded before it is accumulated).
float GemvMirror(QuantType type, const std::uint8_t* row, const float* x,
                 std::size_t k) {
  float lanes[32] = {};
  if (type == QuantType::kQ8_0) {
    const auto t = Kernel(type);
    for (std::size_t lane = 0; lane < 32; ++lane)
      for (std::size_t sb = lane; sb < k / 16; sb += 32) {
        kq::QuantSub16 d;
        kq::DecodeQuantSub16(t, row, sb, d);
        float dot = 0.0F;
        for (int j = 0; j < 16; ++j)
          dot += static_cast<float>(d.q[j]) * x[sb * 16 + j];
        const float contribution = d.scale * dot;
        lanes[lane] += contribution;
      }
    for (int offset = 16; offset >= 1; offset /= 2) {
      float next[32];
      for (int lane = 0; lane < 32; ++lane)
        next[lane] = lanes[lane] + lanes[lane ^ offset];
      std::memcpy(lanes, next, sizeof lanes);
    }
    return lanes[0];
  }
  const auto t = Kernel(type);
  for (std::size_t lane = 0; lane < 32; ++lane)
    for (std::size_t sb = lane; sb < k / 16; sb += 32) {
      kq::QuantSub16 d;
      kq::DecodeQuantSub16(t, row, sb, d);
      float dot = 0.0F, xsum = 0.0F;
      for (int j = 0; j < 16; ++j) {
        const float xv = x[sb * 16 + j];
        dot += static_cast<float>(d.q[j]) * xv;
        xsum += xv;
      }
      lanes[lane] += (d.scale * dot) - (d.offset * xsum);
    }
  for (int offset = 16; offset >= 1; offset /= 2) {
    float next[32];
    for (int lane = 0; lane < 32; ++lane)
      next[lane] = lanes[lane] + lanes[lane ^ offset];
    std::memcpy(lanes, next, sizeof lanes);
  }
  return lanes[0];
}

struct Rng {
  std::uint64_t s;
  std::uint64_t Next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  float Uniform() {  // [-1, 1)
    return static_cast<float>(
        static_cast<double>(Next() >> 11) / 9007199254740992.0 * 2.0 - 1.0);
  }
};

// A finite, positive binary16 scale in [2^-9, 2^1).
std::uint16_t RandomScale(Rng& rng) {
  const auto exponent = 6 + rng.Next() % 10;
  return static_cast<std::uint16_t>((exponent << 10) | (rng.Next() & 1023));
}

void PutU16(std::uint8_t* p, std::uint16_t v) {
  p[0] = static_cast<std::uint8_t>(v & 0xFF);
  p[1] = static_cast<std::uint8_t>(v >> 8);
}

std::vector<std::uint8_t> RandomRows(QuantType type, std::size_t rows,
                                     std::size_t k, Rng& rng, int pattern) {
  const auto block = BlockBytes(type);
  const auto row_bytes = RowBytes(type, k);
  std::vector<std::uint8_t> bytes(rows * row_bytes);
  for (auto& b : bytes)
    b = pattern == 0   ? static_cast<std::uint8_t>(rng.Next())
        : pattern == 1 ? 0xFF
                       : 0x00;
  for (std::size_t at = 0; at < bytes.size(); at += block) {
    auto* p = bytes.data() + at;
    switch (type) {
      case QuantType::kQ8_0:
        PutU16(p, RandomScale(rng));
        break;
      case QuantType::kQ4_K:
      case QuantType::kQ5_K:
        PutU16(p, RandomScale(rng));
        PutU16(p + 2, RandomScale(rng));
        break;
      case QuantType::kQ6_K:
        PutU16(p + 208, RandomScale(rng));
        break;
      default:
        break;
    }
  }
  return bytes;
}

// Every check on `rows` rows of width k stored as `type`.
void CheckRows(const std::string& label, QuantType type,
               const std::uint8_t* bytes, std::size_t rows, std::size_t k,
               Rng& rng) {
  const auto row_bytes = RowBytes(type, k);
  Expect(kq::QuantRowBytes(Kernel(type), k) == row_bytes &&
             kq::QuantBlockBytes(Kernel(type)) == BlockBytes(type) &&
             kq::QuantBlockQK(Kernel(type)) == BlockElements(type),
         label + ": row and block sizes");
  std::vector<float> want(k), got(k);
  std::size_t mismatches = 0;
  std::vector<float> x(k);
  for (auto& v : x)
    v = rng.Uniform();
  double worst_batch = 0.0, worst_gemv = 0.0;
  bool orders_agree = true;
  for (std::size_t r = 0; r < rows; ++r) {
    const auto* row = bytes + r * row_bytes;
    spec::Row(type, row, want.data(), k);
    OracleRow(type, row, got.data(), k);
    double reference = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
      const float decoded = kq::QuantBlockElement(Kernel(type), row, i);
      const float shared = SharedDecode(type, row, i);
      if (!SameBits(want[i], got[i]) || !SameBits(want[i], decoded) ||
          !SameBits(want[i], shared))
        ++mismatches;
      reference += static_cast<double>(want[i]) * static_cast<double>(x[i]);
    }
    const float batch = BatchMirror(type, row, x.data(), k);
    const float gemv = GemvMirror(type, row, x.data(), k);
    orders_agree = orders_agree && SameBits(batch, gemv);
    double scale = 0.0;
    for (std::size_t i = 0; i < k; ++i)
      scale += std::fabs(static_cast<double>(want[i]) * x[i]);
    if (scale > 0.0) {
      worst_batch = std::max(worst_batch, std::fabs(batch - reference) / scale);
      worst_gemv = std::max(worst_gemv, std::fabs(gemv - reference) / scale);
    }
  }
  Expect(mismatches == 0, label + ": " + std::to_string(mismatches) +
                              " elements differ between spec, oracle and "
                              "device decode");
  Expect(orders_agree,
         label + ": batch-kernel and GEMV orders give different bits");
  Expect(worst_batch <= 2e-6 && worst_gemv <= 2e-6,
         label + ": mirror dot off the double product (" +
             std::to_string(worst_batch) + ", " + std::to_string(worst_gemv) +
             ")");
  std::printf(
      "%-34s %4zu rows x %6zu: decode bit-exact %s, mirror error "
      "batch %.2e gemv %.2e (of sum |w x|)\n",
      label.c_str(), rows, k, mismatches ? "NO" : "yes", worst_batch,
      worst_gemv);
}

// ---- M4 (verify): the loop nest of any block shape ----
struct Geometry {
  std::string name;
  kq::RowsShape shape;
  std::size_t batch = 0;
  bool distributed = false;
};

// small_batch_gemm.hpp kCompact (NarrowIndex is true in every launch here).
bool Compact(QuantType type, const Geometry& g) {
  return (type == QuantType::kQ4_K && g.batch >= 3 &&
          g.shape.rows_per_wave == 4 && g.shape.tiles == 2) ||
         (g.batch == 8 && g.shape.tiles == 1 && type == QuantType::kQ5_K);
}

// SmallBatchKQuantExactFp32GEMMKernel for one launch of shape `g` (one token
// group, no SwiGLU, not ragged): y [batch][m] for w [m][k] and x [batch][k].
// The dot of a sub-block is mirrored in the generic loop order; the kernel's
// scheduled variant (explicit FMAs, rows outside tokens) keeps every output's
// order, which is what this file can show (contraction is off here).
std::vector<float> GeometryMirror(QuantType type, const std::uint8_t* w,
                                  std::size_t m, std::size_t k,
                                  const std::vector<float>& x,
                                  const Geometry& g) {
  const auto t = Kernel(type);
  const auto& s = g.shape;
  const bool affine = type == QuantType::kQ4_K || type == QuantType::kQ5_K;
  const std::size_t lanes = s.lanes, phases = 32 / lanes, batch = g.batch;
  const std::size_t rows = s.rows_per_wave, warps = s.waves * phases;
  const std::size_t subs_per_tile = lanes * s.tiles, num_sub = k / 16;
  const bool compact = Compact(type, g);
  const std::size_t stride = 16 + (compact ? 0 : 4);
  const std::size_t tile_stride = subs_per_tile * stride;
  const std::size_t row_bytes = RowBytes(type, k);
  std::vector<float> y(batch * m, NAN);
  std::vector<float> staged(batch * tile_stride), sums_x(batch * subs_per_tile);
  std::vector<kq::QuantSub16> decoded(rows);
  std::vector<float> dots(rows * s.tokens_per_step);
  for (std::size_t block = 0; block * s.RowsPerBlock() < m; ++block) {
    // partials [warp][lane][phase][row][token]
    std::vector<float> sums(warps * lanes * phases * rows * batch, 0.0F);
    const auto at = [&](std::size_t wp, std::size_t ln, std::size_t ph,
                        std::size_t r, std::size_t token) -> float& {
      return sums[(((wp * lanes + ln) * phases + ph) * rows + r) * batch +
                  token];
    };
    for (std::size_t tile_base = 0; tile_base < num_sub;
         tile_base += 32 * s.tiles) {
      for (std::size_t phase = 0; phase < phases; ++phase) {
        for (std::size_t token = 0; token < batch; ++token)
          for (std::size_t sub = 0; sub < subs_per_tile; ++sub) {
            const std::size_t source = tile_base + phase * lanes + sub;
            float* dst = staged.data() + token * tile_stride + sub * stride;
            float total = 0.0F;
            for (std::size_t vector = 0; vector < 4; ++vector) {
              float value[4] = {0.0F, 0.0F, 0.0F, 0.0F};
              if (source < num_sub)
                std::memcpy(value,
                            x.data() + token * k + source * 16 + vector * 4,
                            sizeof value);
              const std::size_t group =
                  compact ? vector ^ ((sub >> 1U) & 3U) : vector;
              std::memcpy(dst + group * 4, value, sizeof value);
              for (const float v : value)
                total += v;
            }
            sums_x[token * subs_per_tile + sub] = total;
          }
        for (std::size_t wp = 0; wp < warps; ++wp) {
          const std::size_t row_base = (block * warps + wp) * rows;
          for (std::size_t ln = 0; ln < lanes; ++ln)
            for (std::size_t tile = 0; tile < s.tiles; ++tile) {
              const std::size_t slot = tile * 32 + ln;
              const std::size_t sub = tile_base + phase * lanes + slot;
              if (sub >= num_sub)
                continue;
              for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t row = std::min(row_base + r, m - 1);
                kq::DecodeQuantSub16<true>(t, w + row * row_bytes, sub,
                                           decoded[r]);
              }
              for (std::size_t token_base = 0; token_base < batch;
                   token_base += s.tokens_per_step) {
                std::fill(dots.begin(), dots.end(), 0.0F);
                for (std::size_t group = 0; group < 4; ++group)
                  for (std::size_t lt = 0; lt < s.tokens_per_step; ++lt) {
                    const std::size_t input_group =
                        compact ? group ^ ((slot >> 1U) & 3U) : group;
                    const float* xv = staged.data() +
                                      (token_base + lt) * tile_stride +
                                      slot * stride + input_group * 4;
                    for (std::size_t r = 0; r < rows; ++r) {
                      const std::int8_t* q = decoded[r].q + group * 4;
                      float& dot = dots[r * s.tokens_per_step + lt];
                      for (int e = 0; e < 4; ++e)
                        dot += static_cast<float>(q[e]) * xv[e];
                    }
                  }
                for (std::size_t r = 0; r < rows; ++r)
                  for (std::size_t lt = 0; lt < s.tokens_per_step; ++lt) {
                    const std::size_t token = token_base + lt;
                    const float dot = dots[r * s.tokens_per_step + lt];
                    if (affine) {
                      at(wp, ln, phase, r, token) +=
                          (decoded[r].scale * dot) -
                          (decoded[r].offset *
                           sums_x[token * subs_per_tile + slot]);
                    } else {
                      const float contribution = decoded[r].scale * dot;
                      at(wp, ln, phase, r, token) += contribution;
                    }
                  }
              }
            }
        }
      }
    }
    // The reduction of every (row, token) of every warp.
    for (std::size_t wp = 0; wp < warps; ++wp)
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t row = (block * warps + wp) * rows + r;
        if (!g.distributed) {
          for (std::size_t token = 0; token < batch; ++token) {
            std::vector<float> v(lanes);
            for (std::size_t ln = 0; ln < lanes; ++ln) {
              v[ln] = at(wp, ln, 0, r, token);
              if (phases == 2)
                v[ln] += at(wp, ln, 1, r, token);
            }
            for (std::size_t offset = lanes / 2; offset >= 1; offset /= 2) {
              std::vector<float> next(lanes);
              for (std::size_t ln = 0; ln < lanes; ++ln)
                next[ln] = v[ln] + v[ln ^ offset];
              v = next;
            }
            if (row < m)
              y[token * m + row] = v[0];
          }
          continue;
        }
        // ReduceKQuantColumns: the columns halve while the lanes pair up.
        const std::size_t columns = batch <= 8 ? 8 : 16;
        std::vector<std::vector<float>> v(lanes,
                                          std::vector<float>(columns, 0.0F));
        for (std::size_t ln = 0; ln < lanes; ++ln)
          for (std::size_t token = 0; token < batch; ++token) {
            v[ln][token] = at(wp, ln, 0, r, token);
            if (phases == 2)
              v[ln][token] += at(wp, ln, 1, r, token);
          }
        std::size_t offset = lanes / 2, width = columns;
        for (; width > 1; width /= 2, offset /= 2) {
          const std::size_t half = width / 2;
          auto next = v;
          for (std::size_t ln = 0; ln < lanes; ++ln) {
            const bool high = (ln & offset) != 0;
            const std::size_t partner = ln ^ offset;
            for (std::size_t j = 0; j < half; ++j) {
              const float own = high ? v[ln][j + half] : v[ln][j];
              const float other = high ? v[partner][j + half] : v[partner][j];
              next[ln][j] = own + other;
            }
          }
          v = next;
        }
        for (; offset >= 1; offset /= 2) {
          auto next = v;
          for (std::size_t ln = 0; ln < lanes; ++ln)
            next[ln][0] = v[ln][0] + v[ln ^ offset][0];
          v = next;
        }
        const std::size_t per_token = lanes / columns;
        for (std::size_t ln = 0; ln < lanes; ln += per_token) {
          const std::size_t token = ln / per_token;
          if (token < batch && row < m)
            y[token * m + row] = v[ln][0];
        }
      }
  }
  return y;
}

struct NarrowCase {
  kq::RowsShapeId id;
  const char* name;
  QuantType type;
  std::size_t width;
};
constexpr NarrowCase kNarrowCases[] = {
    {kq::RowsShapeId::kQ4Width4, "Q4_K width 4", QuantType::kQ4_K, 4},
    {kq::RowsShapeId::kQ4Width4Down, "Q4_K width 4 down", QuantType::kQ4_K, 4},
    {kq::RowsShapeId::kQ4Width5, "Q4_K width 5", QuantType::kQ4_K, 5},
    {kq::RowsShapeId::kQ4Width5Down, "Q4_K width 5 down", QuantType::kQ4_K, 5},
    {kq::RowsShapeId::kQ4Width9, "Q4_K width 9", QuantType::kQ4_K, 9},
    {kq::RowsShapeId::kQ4Width8, "Q4_K width 8", QuantType::kQ4_K, 8},
    {kq::RowsShapeId::kQ5Width4, "Q5_K width 4", QuantType::kQ5_K, 4},
    {kq::RowsShapeId::kQ5Width8, "Q5_K width 8", QuantType::kQ5_K, 8},
    {kq::RowsShapeId::kQ5Width8Down, "Q5_K width 8 down", QuantType::kQ5_K, 8},
    {kq::RowsShapeId::kQ6Width4, "Q6_K width 4", QuantType::kQ6_K, 4},
    {kq::RowsShapeId::kQ6Width8, "Q6_K width 8", QuantType::kQ6_K, 8},
    {kq::RowsShapeId::kQ6Width8Head, "Q6_K width 8 head", QuantType::kQ6_K, 8},
    {kq::RowsShapeId::kQ8Width4, "Q8_0 width 4", QuantType::kQ8_0, 4},
    {kq::RowsShapeId::kQ8Width8, "Q8_0 width 8", QuantType::kQ8_0, 8},
};

void NarrowOrder() {
  // The launch width of a call (gguf_plan.hpp, plan section 1.2).
  namespace plan = gguf_plan;
  for (std::size_t rows = 1; rows <= 40; ++rows)
    for (const bool gemv : {false, true})
      for (const bool narrow : {false, true}) {
        const auto width =
            plan::LaunchWidth(rows, gemv, narrow, QuantType::kQ5_K);
        const auto want = gemv && rows == 1     ? 1
                          : narrow && rows <= 4 ? 4
                          : narrow && rows <= 8 ? 8
                                                : plan::kGroupRows;
        Expect(width == static_cast<std::size_t>(want),
               "LaunchWidth(" + std::to_string(rows) + ")");
        for (auto type : {QuantType::kQ6_K, QuantType::kQ8_0})
          Expect(plan::LaunchWidth(rows, gemv, narrow, type) == width,
                 "non-Q4_K projection changed its launch width");
        const auto q4 = plan::LaunchWidth(rows, gemv, narrow, QuantType::kQ4_K);
        Expect(q4 == (narrow && (rows == 5 || rows == 9) ? rows : width),
               "Q4_K launch width for " + std::to_string(rows) + " rows");
        Expect(width == 1 || width >= rows || width == plan::kGroupRows,
               "a launch holds its rows");
      }
  // On since 0.4.0 (device: narrow bits same on every class of the three
  // files, G-inv and D1 with it on; docs/QUALITY.md).
  Expect(plan::kNarrowRowsDefault, "narrow_rows is on by default");
  // The shape choice per type and width keeps to that type and width; the
  // donor's down and head shapes are taken where they apply.
  const struct {
    std::size_t m, k;
  } classes[] = {{19968, 6656}, {6656, 19968}, {4096, 6656},  {6656, 4096},
                 {256, 6656},   {1024, 6656},  {6656, 33280}, {201818, 6656}};
  for (const auto& c : classes)
    for (const auto& n : kNarrowCases) {
      const auto id = kq::SelectRowsShape(Kernel(n.type), n.width, c.m, c.k);
      const auto& chosen = kNarrowCases[static_cast<std::size_t>(id)];
      Expect(
          chosen.id == id && chosen.type == n.type && chosen.width == n.width,
          std::string(n.name) + ": shape of another type or width");
      Expect(kq::Shape(id).RowsPerBlock() > 0 &&
                 n.width % kq::Shape(id).tokens_per_step == 0,
             std::string(n.name) + ": token step divides the width");
    }
  Expect(kq::SelectRowsShape(kq::GgmlType::kQ6_K, 8, 201818, 6656) ==
                 kq::RowsShapeId::kQ6Width8Head &&
             kq::SelectRowsShape(kq::GgmlType::kQ4_K, 4, 6656, 19968) ==
                 kq::RowsShapeId::kQ4Width4Down &&
             kq::SelectRowsShape(kq::GgmlType::kQ4_K, 5, 6656, 19968) ==
                 kq::RowsShapeId::kQ4Width5Down &&
             kq::SelectRowsShape(kq::GgmlType::kQ5_K, 8, 6656, 19968) ==
                 kq::RowsShapeId::kQ5Width8Down &&
             kq::SelectRowsShape(kq::GgmlType::kQ4_K, 4, 19968, 6656) ==
                 kq::RowsShapeId::kQ4Width4,
         "the down and head shapes");

  // Every shape against the one-output batch mirror, bit for bit.
  Rng rng{0x2545F4914F6CDD1DULL};
  const Geometry sixteen{"sixteen-row", {8, 6, 1, 4, 1, 32}, 16, false};
  for (const auto type : {QuantType::kQ8_0, QuantType::kQ4_K, QuantType::kQ5_K,
                          QuantType::kQ6_K}) {
    std::vector<Geometry> shapes{sixteen};
    for (const auto& n : kNarrowCases)
      if (n.type == type)
        shapes.push_back({n.name, kq::Shape(n.id), n.width,
                          kq::RowsDistributedOutput(Kernel(type), n.width)});
    for (const std::size_t k : {256, 768, 6656}) {
      // More than one block of every shape, and a partial last block.
      const std::size_t m = 67;
      const auto w = RandomRows(type, m, k, rng, 0);
      std::vector<float> x(16 * k);
      for (auto& v : x)
        v = rng.Uniform();
      const auto row_bytes = RowBytes(type, k);
      for (const auto& g : shapes) {
        const auto y = GeometryMirror(type, w.data(), m, k, x, g);
        std::size_t differ = 0;
        for (std::size_t token = 0; token < g.batch; ++token)
          for (std::size_t row = 0; row < m; ++row)
            if (!SameBits(y[token * m + row],
                          BatchMirror(type, w.data() + row * row_bytes,
                                      x.data() + token * k, k)))
              ++differ;
        Expect(differ == 0, g.name + " k=" + std::to_string(k) + ": " +
                                std::to_string(differ) +
                                " outputs differ from the sixteen-row order");
        std::printf(
            "%-22s k=%5zu: %zu x %2zu outputs, order %s the "
            "sixteen-row mirror\n",
            g.name.c_str(), k, m, g.batch, differ ? "DIFFERS from" : "same as");
      }
    }
  }
}
// ---- end M4 (verify) ----

void HandBuilt() {
  Rng rng{0x9E3779B97F4A7C15ULL};
  const QuantType types[] = {QuantType::kQ8_0, QuantType::kQ4_K,
                             QuantType::kQ5_K, QuantType::kQ6_K};
  for (const auto type : types) {
    const std::string name(QuantTypeName(type));
    for (int pattern = 0; pattern < 3; ++pattern) {
      for (const std::size_t k : {256, 768, 6656}) {
        const auto rows = RandomRows(type, 8, k, rng, pattern);
        CheckRows(name +
                      (pattern == 0   ? " random"
                       : pattern == 1 ? " all-ones"
                                      : " all-zero") +
                      " k=" + std::to_string(k),
                  type, rows.data(), 8, k, rng);
      }
    }
  }
  // Literal values, independent of the three dequantizers: a Q4_K block with
  // d = 1, dmin = 0.5, sub-block 0 scale 3 / min 2, sub-block 5 scale
  // 0x21 / min 0x34 (6-bit packed), qs[0] = 0x9A.
  std::vector<std::uint8_t> block(144, 0);
  PutU16(block.data(), 0x3C00);      // 1.0
  PutU16(block.data() + 2, 0x3800);  // 0.5
  block[4 + 0] = 3;                  // sc[0]
  block[4 + 4] = 2;                  // m[0]
  // sub-block 5: sc = (scales[9] & 15) | (scales[1] >> 6) << 4,
  //              m  = (scales[9] >> 4) | (scales[5] >> 6) << 4.
  block[4 + 9] = 0x41;        // sc low 1, m low 4
  block[4 + 1] = 0x80;        // sc high bits 2 -> sc = 0x21
  block[4 + 5] = 0xC0;        // m high bits 3 -> m = 0x34
  block[16 + 0] = 0x9A;       // element 0: low nibble 10; element 32: high 9
  block[16 + 64] = 0x07;      // element 128 (sub-block 4, low): 7
  block[16 + 64 + 1] = 0x50;  // element 161 (sub-block 5, high): 5
  const auto e = [&](std::size_t i) {
    return kq::QuantBlockElement(kq::GgmlType::kQ4_K, block.data(), i);
  };
  Expect(e(0) == 3.0F * 10 - 0.5F * 2, "Q4_K literal element 0");
  Expect(e(32) == 0.0F * 9 - 0.0F, "Q4_K literal element 32 (scale 0)");
  Expect(e(161) == 33.0F * 5 - 0.5F * 52, "Q4_K literal element 161");
  std::vector<float> row(256);
  spec::Q4_K(block.data(), row.data(), 256);
  Expect(row[0] == e(0) && row[161] == e(161) && row[128] == e(128),
         "Q4_K literal block, spec");
}

int Real() {
  if (!muse_test::AnyMainConfigured())
    return 77;
  auto main = muse_test::MainFileVariable();
  if (!main)
    main = FindMainGguf(*muse_test::DirectoryVariable());
  if (!main) {
    Expect(false,
           "no muse-glimmer GGUF in GUFO_MUSE_GLIMMER_GGUF_FILE or "
           "GUFO_MUSE_GLIMMER_GGUF");
    return 1;
  }
  const auto files = OpenGgufFiles(*main);
  std::ifstream input(*main, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + main->string());
  const auto read = [&](const GgufTensor& t, std::size_t first,
                        std::size_t rows) {
    std::vector<std::uint8_t> bytes(rows * t.row_bytes());
    input.seekg(static_cast<std::streamoff>(t.offset + first * t.row_bytes()));
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input)
      throw std::runtime_error("short read of " + t.name);
    return bytes;
  };
  Rng rng{0xD1B54A32D192ED03ULL};
  std::map<std::string, const GgufTensor*> classes;
  for (const auto& t : files.tensors) {
    if (!IsBlockType(t.type))
      continue;
    const auto key = std::string(QuantTypeName(t.type)) + " " +
                     std::to_string(t.cols()) + "x" + std::to_string(t.rows());
    classes.emplace(key, &t);
  }
  for (const auto& [key, t] : classes) {
    // 16 rows at the start, the middle and the end of the tensor.
    const std::size_t rows = t->rows();
    for (const std::size_t first : {std::size_t{0}, rows / 2, rows - 16}) {
      const auto bytes = read(*t, first, 16);
      CheckRows(t->name + " rows " + std::to_string(first), t->type,
                bytes.data(), 16, t->cols(), rng);
    }
  }
  for (const auto role : {GgufRole::kTokenEmbd, GgufRole::kOutput}) {
    const auto& t = files.Find(role);
    const auto bytes = read(t, 1000, 64);
    CheckRows(t.name + " 64 rows", t.type, bytes.data(), 64, t.cols(), rng);
  }
  std::cout << classes.size() << " (type, shape) classes checked\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--real") {
      const int status = Real();
      if (status)
        return status;
    } else {
      HandBuilt();
      NarrowOrder();  // M4 (verify)
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "gguf_kquant_cpu: ok\n";
  return 0;
}
