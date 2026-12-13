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
#include "third_party/gufo-qwen-kernels/ggml_dequant.hpp"
#include "third_party/gufo-qwen-kernels/quant_blocks.hpp"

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
// QuantWarpBlockDot.
float GemvMirror(QuantType type, const std::uint8_t* row, const float* x,
                 std::size_t k) {
  float lanes[32] = {};
  if (type == QuantType::kQ8_0) {
    float sum = 0.0F;
    for (std::size_t b = 0; b < k / 32; ++b) {
      const float d = spec::Half(spec::U16(row + b * 34));
      float dots[32];
      for (int lane = 0; lane < 32; ++lane)
        dots[lane] = static_cast<float>(
                         static_cast<std::int8_t>(row[b * 34 + 2 + lane])) *
                     x[b * 32 + lane];
      for (int offset = 16; offset >= 1; offset /= 2) {
        float next[32];
        for (int lane = 0; lane < 32; ++lane)
          next[lane] = dots[lane] + dots[lane ^ offset];
        std::memcpy(dots, next, sizeof dots);
      }
      sum += d * dots[0];
    }
    return sum;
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
    if (type != QuantType::kQ8_0)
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
