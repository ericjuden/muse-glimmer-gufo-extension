// Own work (MIT); see gguf_ops.hpp. The K-quant products call the vendored
// Gufo kernels (third_party/gufo-qwen-kernels, MIT, Gufo v0.41.0 06aea4c);
// the embedding and test dequantization use their block decode
// (quant_blocks.hpp DecodeQuantSub16).
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/hip/gguf_ops.hpp"
#include "muse_glimmer/hip/launch_geometry.hpp"
#include "third_party/gufo-qwen-kernels/attention_q4.hpp"
#include "third_party/gufo-qwen-kernels/gemv.hpp"
#include "third_party/gufo-qwen-kernels/quant_blocks.hpp"
#include "third_party/gufo-qwen-kernels/small_batch_quant16_wave64.hpp"
#include "third_party/gufo-qwen-kernels/small_batch_rows_wave64.hpp"

namespace muse_glimmer::gguf_ops {
namespace {

namespace kq = ::muse_glimmer::gufo_kernels;

constexpr unsigned kRowThreads = 256;
constexpr unsigned kPointThreads = 256;

void CheckLaunch(const char* what) {
  const auto status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Muse-Glimmer GGUF kernel ") + what +
                             ": " + hipGetErrorString(status));
}

kq::GgmlType ToKernelType(QuantType type) {
  switch (type) {
    case QuantType::kF32:
      return kq::GgmlType::kF32;
    case QuantType::kQ8_0:
      return kq::GgmlType::kQ8_0;
    case QuantType::kQ4_K:
      return kq::GgmlType::kQ4_K;
    case QuantType::kQ5_K:
      return kq::GgmlType::kQ5_K;
    case QuantType::kQ6_K:
      return kq::GgmlType::kQ6_K;
  }
  throw std::invalid_argument("Muse-Glimmer GGUF: unknown storage type");
}

// Sum of a block's double partials, fixed tree (blockDim.x a power of two).
__device__ double BlockSumDouble(double value, double* scratch) {
  const unsigned t = threadIdx.x;
  scratch[t] = value;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s)
      scratch[t] += scratch[t + s];
    __syncthreads();
  }
  const double total = scratch[0];
  __syncthreads();
  return total;
}

// One sub-block of 16 values of a stored row; F32 rows are read directly.
__device__ void DecodeSixteen(QuantType type, const void* row, std::size_t sub,
                              float out[16]) {
  if (type == QuantType::kF32) {
    const float* values = static_cast<const float*>(row) + sub * 16;
    for (int j = 0; j < 16; ++j)
      out[j] = values[j];
    return;
  }
  kq::QuantSub16 decoded;
  kq::DecodeQuantSub16(static_cast<kq::GgmlType>(static_cast<int>(type)), row,
                       sub, decoded);
  for (int j = 0; j < 16; ++j)
    out[j] =
        (decoded.scale * static_cast<float>(decoded.q[j])) - decoded.offset;
}

__global__ void EmbedRowsKernel(QuantType type, const char* table,
                                std::size_t row_bytes, const std::uint32_t* ids,
                                float* out, std::size_t width, float eps) {
  __shared__ double scratch[kRowThreads];
  const std::size_t r = blockIdx.x;
  const char* row = table + static_cast<std::size_t>(ids[r]) * row_bytes;
  float* y = out + r * width;
  double sum = 0.0;
  for (std::size_t sub = threadIdx.x; sub < width / 16; sub += blockDim.x) {
    float values[16];
    DecodeSixteen(type, row, sub, values);
    for (int j = 0; j < 16; ++j) {
      y[sub * 16 + j] = values[j];
      sum += static_cast<double>(values[j] * values[j]);
    }
  }
  const double total = BlockSumDouble(sum, scratch);
  const float mean = static_cast<float>(total / static_cast<double>(width));
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::size_t sub = threadIdx.x; sub < width / 16; sub += blockDim.x)
    for (int j = 0; j < 16; ++j)
      y[sub * 16 + j] = y[sub * 16 + j] * scale;
}

struct DraftIds {
  std::uint32_t anchor, mask;
  __device__ std::uint32_t operator[](std::size_t row) const {
    return row == 0 ? anchor : mask;
  }
};

template<class Ids>
__global__ void GatherRowsKernel(QuantType type, const char* table,
                                 std::size_t row_bytes, Ids ids, float* out,
                                 std::size_t width) {
  const std::size_t r = blockIdx.x;
  const char* row = table + static_cast<std::size_t>(ids[r]) * row_bytes;
  for (std::size_t sub = threadIdx.x; sub < width / 16; sub += blockDim.x) {
    float values[16];
    DecodeSixteen(type, row, sub, values);
    for (int j = 0; j < 16; ++j)
      out[r * width + sub * 16 + j] = values[j];
  }
}

__global__ void DequantizeRowsKernel(QuantType type, const char* matrix,
                                     std::size_t row_bytes, std::size_t first,
                                     float* out, std::size_t width) {
  const std::size_t r = blockIdx.x;
  const char* row = matrix + (first + r) * row_bytes;
  for (std::size_t sub = threadIdx.x; sub < width / 16; sub += blockDim.x) {
    float values[16];
    DecodeSixteen(type, row, sub, values);
    for (int j = 0; j < 16; ++j)
      out[r * width + sub * 16 + j] = values[j];
  }
}

template<bool AddResidual, bool StoreTap = false>
__global__ void RmsNormKernel(const float* in, const float* weight, float* out,
                              std::size_t width, float eps, float* tap,
                              std::size_t tap_stride) {
  __shared__ double scratch[kRowThreads];
  const std::size_t r = blockIdx.x;
  const float* x = in + r * width;
  float* y = out + r * width;
  double sum = 0.0;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    sum += static_cast<double>(x[i] * x[i]);
  const double total = BlockSumDouble(sum, scratch);
  const float mean = static_cast<float>(total / static_cast<double>(width));
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float normed = x[i] * scale;
    if constexpr (AddResidual) {
      // Round where the unfused kernel stored the weighted branch. An FMA
      // with the residual would change the target's verification logits.
      y[i] += __fmul_rn(normed, weight[i]);
      if constexpr (StoreTap)
        tap[r * tap_stride + i] = y[i];
    } else {
      y[i] = weight ? normed * weight[i] : normed;
    }
  }
}

constexpr unsigned kHeadThreads = 128;

__global__ void HeadRmsNormKernel(float* values, const float* weight,
                                  std::size_t heads, std::size_t dim,
                                  std::size_t row_stride, float eps) {
  __shared__ double scratch[kHeadThreads];
  const std::size_t r = blockIdx.x;
  const std::size_t h = blockIdx.y;
  float* x = values + r * row_stride + h * dim;
  double sum = 0.0;
  for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x)
    sum += static_cast<double>(x[i] * x[i]);
  const double total = BlockSumDouble(sum, scratch);
  const float mean = static_cast<float>(total / static_cast<double>(dim));
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x)
    x[i] = (x[i] * scale) * weight[i];
  (void)heads;
}

__global__ void RopeNormKernel(float* values, std::size_t heads,
                               std::size_t dim, std::size_t start,
                               const float* cosines, const float* sines) {
  const std::size_t r = blockIdx.x;
  const std::size_t h = blockIdx.y;
  const std::size_t half = dim / 2;
  float* x = values + (r * heads + h) * dim;
  const std::size_t position = start + r;
  for (std::size_t i = threadIdx.x; i < half; i += blockDim.x) {
    const float c = cosines[position * half + i];
    const float s = sines[position * half + i];
    const float x0 = x[2 * i];
    const float x1 = x[2 * i + 1];
    x[2 * i] = x0 * c - x1 * s;
    x[2 * i + 1] = x0 * s + x1 * c;
  }
}

// [tile][KV head][8-channel group][position within tile][channel].
// The score lanes for consecutive positions read adjacent groups of four
// half2s. Values remain row-major as their lanes read consecutive channels.
template<bool Draft>
__device__ unsigned KeyOffset(unsigned position, unsigned channel) {
  constexpr unsigned tile = Draft ? kDraftKeyTile : kTargetKeyTile;
  constexpr unsigned width = (Draft ? 8 : 2) * 128;
  return (position / tile) * (tile * width) + (channel / 8) * (tile * 8) +
         (position % tile) * 8 + channel % 8;
}

// One wave per 128-channel head. The four values per lane are 32
// channels apart. Reduce 64 and 32 apart first, then 16 through 1,
// in exactly the same tree as HeadRmsNormKernel's double reduction.
template<bool Rotate>
__global__ void PrepareHeads128Kernel(float* q, const float* k, const float* v,
                                      const float* q_weight,
                                      const float* k_weight, __half* k_cache,
                                      __half* v_cache, std::size_t start,
                                      float eps, const float* cosines,
                                      const float* sines, bool tiled_keys) {
  const unsigned lane = threadIdx.x;
  const bool key = blockIdx.y >= 32;
  const unsigned head = key ? blockIdx.y - 32 : blockIdx.y;
  const auto pos = start + blockIdx.x;
  const unsigned base = (blockIdx.x * (key ? 2 : 32) + head) * 128;
  const float* input = key ? k : q;
  const float* weight = key ? k_weight : q_weight;
  float x[4];
  double squares[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = input[base + lane + 32 * i];
    squares[i] = static_cast<double>(x[i] * x[i]);
  }
  double total = (squares[0] + squares[2]) + (squares[1] + squares[3]);
#pragma unroll
  for (int step = 16; step; step /= 2)
    total += __shfl_xor(total, step, 32);
  const float scale = 1.F / sqrtf(static_cast<float>(total / 128.0) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned col = lane + 32 * i;
    float normalized = (x[i] * scale) * weight[col];
    if constexpr (Rotate) {
      const auto pair = pos * 64 + col / 2;
      const float c = cosines[pair], s = sines[pair];
      const float neighbor = __shfl_xor(normalized, 1, 32);
      const float x0 = lane % 2 ? neighbor : normalized;
      const float x1 = lane % 2 ? normalized : neighbor;
      normalized = lane % 2 ? x0 * s + x1 * c : x0 * c - x1 * s;
    }
    if (key) {
      const auto index = (pos * 2 + head) * 128 + col;
      const auto key_index =
          tiled_keys
              ? KeyOffset<false>(static_cast<unsigned>(pos), head * 128 + col)
              : index;
      k_cache[key_index] = __float2half_rn(normalized);
      v_cache[index] = __float2half_rn(v[base + col]);
    } else {
      q[base + col] = normalized;
    }
  }
}

__global__ void WriteKvKernel(const float* k, const float* v, void* k_cache,
                              void* v_cache, std::size_t count,
                              std::size_t offset, bool fp32,
                              unsigned tiled_width) {
  const std::size_t i =
      (static_cast<std::size_t>(blockIdx.y) * gridDim.x + blockIdx.x) *
          blockDim.x +
      threadIdx.x;
  if (i >= count)
    return;
  if (fp32) {
    static_cast<float*>(k_cache)[offset + i] = k[i];
    static_cast<float*>(v_cache)[offset + i] = v[i];
  } else {
    auto key_index = offset + i;
    if (tiled_width) {
      const auto j = static_cast<unsigned>(key_index);
      key_index = tiled_width == 1024 ? KeyOffset<true>(j / 1024, j % 1024)
                                      : KeyOffset<false>(j / 256, j % 256);
    }
    static_cast<__half*>(k_cache)[key_index] = __float2half_rn(k[i]);
    static_cast<__half*>(v_cache)[offset + i] = __float2half_rn(v[i]);
  }
}

template<bool Fp32>
__device__ float CacheValue(const void* cache, std::size_t index) {
  if constexpr (Fp32)
    return static_cast<const float*>(cache)[index];
  else
    return __half2float(static_cast<const __half*>(cache)[index]);
}

constexpr std::size_t kTile = gguf_plan::kAttentionTile;

// One work-group per (row, query head); blockDim.x == dim (<= 256).
template<bool Fp32>
__global__ void AttentionKernel(const float* q, const void* k_cache,
                                const void* v_cache, float* out,
                                std::size_t start, std::size_t q_heads,
                                std::size_t kv_heads, std::size_t dim,
                                std::size_t window, float scale) {
  extern __shared__ float lds[];
  const std::size_t stride = dim + 1;            // padded key rows
  float* qs = lds;                               // [dim]
  float* keys = qs + dim;                        // [kTile][dim + 1]
  float* probabilities = keys + kTile * stride;  // [kTile]
  float* reduce = probabilities + kTile;         // [kTile]
  const std::size_t r = blockIdx.x;
  const std::size_t h = blockIdx.y;
  const std::size_t t = threadIdx.x;
  const std::size_t position = start + r;
  const std::size_t kv = h / (q_heads / kv_heads);
  const std::size_t width = kv_heads * dim;
  const std::size_t first = gguf_plan::FirstKey(position, window);
  qs[t] = q[(r * q_heads + h) * dim + t];
  float m = -INFINITY;
  float l = 0.0F;
  float acc = 0.0F;
  __syncthreads();
  for (std::size_t tile = first; tile <= position; tile += kTile) {
    const std::size_t n =
        position + 1 - tile < kTile ? position + 1 - tile : kTile;
    for (std::size_t f = t; f < n * dim; f += dim) {
      const std::size_t key = f / dim;
      const std::size_t d = f % dim;
      keys[key * stride + d] =
          CacheValue<Fp32>(k_cache, (tile + key) * width + kv * dim + d);
    }
    __syncthreads();
    float s = -INFINITY;
    if (t < n) {
      float dot = 0.0F;
      for (std::size_t d = 0; d < dim; ++d)
        dot += qs[d] * keys[t * stride + d];
      s = dot * scale;
    }
    if (t < kTile)
      reduce[t] = s;
    __syncthreads();
    for (std::size_t half = kTile / 2; half > 0; half >>= 1) {
      if (t < half)
        reduce[t] = fmaxf(reduce[t], reduce[t + half]);
      __syncthreads();
    }
    const float tile_max = reduce[0];
    __syncthreads();
    const float m_new = fmaxf(m, tile_max);
    const float p = t < n ? expf(s - m_new) : 0.0F;
    if (t < kTile) {
      probabilities[t] = p;
      reduce[t] = p;
    }
    __syncthreads();
    for (std::size_t half = kTile / 2; half > 0; half >>= 1) {
      if (t < half)
        reduce[t] = reduce[t] + reduce[t + half];
      __syncthreads();
    }
    const float tile_sum = reduce[0];
    const float alpha = expf(m - m_new);
    l = l * alpha + tile_sum;
    float weighted = 0.0F;
    for (std::size_t i = 0; i < n; ++i)
      weighted += probabilities[i] *
                  CacheValue<Fp32>(v_cache, (tile + i) * width + kv * dim + t);
    acc = acc * alpha + weighted;
    m = m_new;
    __syncthreads();
  }
  out[(r * q_heads + h) * dim + t] = acc / l;
}

// The target uses two KV heads and the drafter uses eight. One lane
// owns one score and two output channels. Keep paired keys in binary16 in
// LDS (65 pairs per row to avoid bank conflicts), widening only for the dot.
// The arithmetic must match AttentionKernel even on a partial final tile.
static_assert(kTile == 64);
constexpr unsigned kKeyStride = 65;

// The generic tree first combines lanes i and i+32, then halves its stride.
// Each wave repeats that tree and broadcasts lane 0 in the same order.
template<bool Max>
__device__ float ReducePair(float a, float b) {
  float x = Max ? fmaxf(a, b) : a + b;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1) {
    const float y = __shfl_down(x, step, 32);
    x = Max ? fmaxf(x, y) : x + y;
  }
  return __shfl(x, 0, 32);
}

template<bool Max>
__device__ float ReduceTile(const float* values, unsigned lane) {
  return ReducePair<Max>(values[lane], values[lane + 32]);
}

// Short appends do not expose enough independent heads to fill the
// GPU. Work on several 64-key tiles at once within a head, then replay
// their contributions in sequence. Each tile must use the maximum *through
// that tile* for its exponentials. Combining independent softmaxes changes
// the rounding and can change the greedy sequence.
template<unsigned Tiles, bool Draft = false>
__global__ void ParallelAttention128(const float* __restrict__ q,
                                     const __half2* __restrict__ k,
                                     const __half2* __restrict__ v,
                                     float* __restrict__ out, unsigned start,
                                     unsigned window, float scale,
                                     unsigned block_end) {
  static_assert(kTile == 64 && Tiles >= 2);
  const unsigned lane = threadIdx.x % kTile;
  const unsigned group = threadIdx.x / kTile;
  const unsigned offset = (blockIdx.x * 32 + blockIdx.y) * 128;
  constexpr unsigned heads = Draft ? 8 : 2;
  constexpr unsigned stride = heads * 64;
  const unsigned kv = blockIdx.y / (32 / heads);
  const unsigned position = start + blockIdx.x;
  const unsigned first = gguf_plan::FirstKey(position, window);
  // Only the left edge moves for a noncausal proposal block.
  const unsigned last = Draft ? block_end : position;
  __shared__ float query[128], scores[Tiles][kTile], probs[Tiles][kTile];
  __shared__ float maxima[Tiles], totals[Tiles];
  __shared__ float weighted0[Tiles][kTile], weighted1[Tiles][kTile];
  if (threadIdx.x < 128)
    query[threadIdx.x] = q[offset + threadIdx.x];
  float m = -INFINITY, sum = 0, acc0 = 0, acc1 = 0;
  __syncthreads();
  for (unsigned chunk = first; chunk <= last; chunk += kTile * Tiles) {
    const unsigned tile = chunk + group * kTile;
    const unsigned count = tile > last ? 0u : min(64u, last + 1 - tile);
    float score = -INFINITY;
    if (lane < count) {
      float dot = 0;
#pragma unroll 16
      for (unsigned d = 0; d < 64; ++d) {
        const auto index = KeyOffset<Draft>(tile + lane, kv * 128 + 2 * d);
        const auto pair = __half22float2(k[index / 2]);
        dot += query[2 * d] * pair.x;
        dot += query[2 * d + 1] * pair.y;
      }
      score = dot * scale;
    }
    scores[group][lane] = score;
    __syncthreads();
    const float high = ReduceTile<true>(scores[group], lane % 32);
    if (!lane)
      maxima[group] = high;
    __syncthreads();
    float through = m;
#pragma unroll
    for (unsigned i = 0; i < Tiles; ++i)
      if (i <= group)
        through = fmaxf(through, maxima[i]);
    probs[group][lane] = lane < count ? expf(score - through) : 0.F;
    __syncthreads();
    const float mass = ReduceTile<false>(probs[group], lane % 32);
    if (!lane)
      totals[group] = mass;
    const auto base = tile * stride + kv * 64 + lane;
    float x = 0, y = 0;
#pragma unroll 16
    for (unsigned i = 0; i < count; ++i) {
      const auto pair = __half22float2(v[base + i * stride]);
      x += probs[group][i] * pair.x;
      y += probs[group][i] * pair.y;
    }
    weighted0[group][lane] = x;
    weighted1[group][lane] = y;
    __syncthreads();
    // Inactive tail groups have maximum -inf and zero mass. The next
    // scores barrier protects these arrays until the fold is complete.
#pragma unroll
    for (unsigned i = 0; i < Tiles; ++i) {
      const float next = fmaxf(m, maxima[i]);
      const float alpha = expf(m - next);
      m = next;
      if (!group) {
        sum = sum * alpha + totals[i];
        acc0 = acc0 * alpha + weighted0[i][lane];
        acc1 = acc1 * alpha + weighted1[i][lane];
      }
    }
  }
  if (!group) {
    out[offset + 2 * lane] = acc0 / sum;
    out[offset + 2 * lane + 1] = acc1 / sum;
  }
}

// Four adjacent query heads share each load from the same KV head. A wave
// covers 64 keys in two halves, folding them in the same order as ReduceTile.
// Only full target prefill chunks have enough waves to amortize this grouping.
constexpr unsigned kPrefillHeads = 4;
__global__ void PrefillAttention128(const float* __restrict__ q,
                                    const __half2* __restrict__ k,
                                    const __half2* __restrict__ v,
                                    float* __restrict__ out, std::size_t start,
                                    std::size_t window, float scale) {
  constexpr unsigned heads = kPrefillHeads;
  static_assert(kTile == 64 && kTargetKeyTile == 64 && 16 % heads == 0);
  const unsigned lane = threadIdx.x;
  const unsigned head = blockIdx.y * heads;
  const unsigned kv = head / 16;
  const unsigned offset = (blockIdx.x * 32 + head) * 128;
  const unsigned position = start + blockIdx.x;
  const unsigned first = gguf_plan::FirstKey(position, window);
  __shared__ float query[heads][128];
  float m[heads], sum[heads] = {}, acc[heads][4] = {};
#pragma unroll
  for (unsigned h = 0; h < heads; ++h) {
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      query[h][lane + 32 * j] = q[offset + h * 128 + lane + 32 * j];
    m[h] = -INFINITY;
  }
  __syncthreads();
  for (unsigned tile = first; tile <= position; tile += kTile) {
    const unsigned count = min(64u, position + 1 - tile);
    float dot[heads][2] = {};
    // Inactive lanes read the first valid key and contribute zero mass.
    const unsigned lo = tile + (lane < count ? lane : 0);
    const unsigned hi = tile + (lane + 32 < count ? lane + 32 : 0);
#pragma unroll 8
    for (unsigned d = 0; d < 64; ++d) {
      const unsigned channel = kv * 128 + 2 * d;
      const auto a = __half22float2(k[KeyOffset<false>(lo, channel) / 2]);
      const auto b = __half22float2(k[KeyOffset<false>(hi, channel) / 2]);
#pragma unroll
      for (unsigned h = 0; h < heads; ++h) {
        const float x = query[h][2 * d], y = query[h][2 * d + 1];
        dot[h][0] += x * a.x;
        dot[h][1] += x * b.x;
        dot[h][0] += y * a.y;
        dot[h][1] += y * b.y;
      }
    }
    float alpha[heads], p[heads][2];
#pragma unroll
    for (unsigned h = 0; h < heads; ++h) {
      const float a = lane < count ? dot[h][0] * scale : -INFINITY;
      const float b = lane + 32 < count ? dot[h][1] * scale : -INFINITY;
      const float next = fmaxf(m[h], ReducePair<true>(a, b));
      p[h][0] = lane < count ? expf(a - next) : 0.F;
      p[h][1] = lane + 32 < count ? expf(b - next) : 0.F;
      alpha[h] = expf(m[h] - next);
      sum[h] = sum[h] * alpha[h] + ReducePair<false>(p[h][0], p[h][1]);
      m[h] = next;
    }
    float weighted[heads][4] = {};
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
#pragma unroll 8
      for (unsigned i = 0; i < 32 && 32 * half + i < count; ++i) {
        const auto index = (tile + 32 * half + i) * 128 + kv * 64 + lane;
        const auto a = __half22float2(v[index]);
        const auto b = __half22float2(v[index + 32]);
#pragma unroll
        for (unsigned h = 0; h < heads; ++h) {
          const float prob = __shfl(p[h][half], i, 32);
          weighted[h][0] += a.x * prob;
          weighted[h][1] += a.y * prob;
          weighted[h][2] += b.x * prob;
          weighted[h][3] += b.y * prob;
        }
      }
    }
#pragma unroll
    for (unsigned h = 0; h < heads; ++h)
#pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        acc[h][j] = acc[h][j] * alpha[h] + weighted[h][j];
  }
#pragma unroll
  for (unsigned h = 0; h < heads; ++h)
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      out[offset + h * 128 + 2 * lane + (j / 2) * 64 + j % 2] =
          acc[h][j] / sum[h];
}

// One 32-channel group per wave. The offset is measured in units of the
// rounded FP16 scale. This is Meta's fractional representation, not the
// signed zero point used by some integer formats.
struct KvGroup {
  __half scale, offset;
  unsigned char pairs[16];
};
static_assert(sizeof(KvGroup) == gguf_plan::kKvGroupBytes);

__global__ void PackGlobalKv(const float* k, const float* v, KvGroup* keys,
                             KvGroup* values, std::size_t start) {
  const unsigned lane = threadIdx.x % 32;
  const unsigned group = blockIdx.x * 8 + threadIdx.x / 32;
  const float x = (blockIdx.y ? v : k)[group * 32 + lane];
  float low = x, high = x;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1) {
    low = fminf(low, __shfl_xor(low, step, 32));
    high = fmaxf(high, __shfl_xor(high, step, 32));
  }
  const float span = high > low ? high - low : fabsf(high);
  __half d = __float2half_rn(fmaxf(span / 15.F, 0x1p-24F));
  __half z = __float2half_rn(low / __half2float(d));
  // A nearly constant, nonzero row can exceed the FP16 offset range.
  // Widen the scale only if the usual offset cannot be represented.
  if (!isfinite(__half2float(z))) {
    d = __float2half_rn(fmaxf(fabsf(low) * 0x1p-15F, 0x1p-24F));
    z = __float2half_rn(low / __half2float(d));
  }
  auto& out = (blockIdx.y ? values : keys)[start * 8 + group];
  const int code = __float2int_rn(x / __half2float(d) - __half2float(z));
  const int nibble = min(15, max(0, code));
  const int other = __shfl_xor(nibble, 1, 32);
  if (!lane) {
    out.scale = d;
    out.offset = z;
  }
  if (!(lane & 1))
    out.pairs[lane / 2] = static_cast<unsigned char>(nibble | (other << 4));
}

__device__ __forceinline__ __half2 LoadPair(const __half2* cache,
                                            std::size_t index) {
  return cache[index];
}

__device__ __forceinline__ __half2 LoadPair(const KvGroup* cache,
                                            std::size_t index) {
  const auto& group = cache[index / 16];
  const unsigned byte = group.pairs[index % 16];
  const float d = __half2float(group.scale), z = __half2float(group.offset);
  return __floats2half2_rn(((byte & 15u) + z) * d, ((byte >> 4) + z) * d);
}

template<bool Draft, bool Tiled = false, class Cache>
__global__ void Attention128Kernel(const float* q, const Cache* k,
                                   const Cache* v, float* out,
                                   std::size_t start, std::size_t window,
                                   float scale, std::size_t block_end) {
  extern __shared__ float storage[];
  auto* keys = reinterpret_cast<__half2*>(storage);
  __shared__ float query[128], scores[kTile], probabilities[kTile];
  const unsigned t = threadIdx.x;
  const std::size_t offset = (std::size_t(blockIdx.x) * 32 + blockIdx.y) * 128;
  const std::size_t position = start + blockIdx.x;
  const std::size_t first = gguf_plan::FirstKey(position, window);
  // Draft queries see the full block. Its left edge still moves per query.
  const std::size_t last = Draft ? block_end : position;
  constexpr unsigned kv_heads = Draft ? 8 : 2;
  constexpr unsigned stride = kv_heads * 64;
  const unsigned head = blockIdx.y / (32 / kv_heads);
  query[t] = q[offset + t];
  query[t + 64] = q[offset + t + 64];
  if constexpr (Tiled)
    __syncthreads();
  float m = -INFINITY, sum = 0, acc0 = 0, acc1 = 0;
  for (std::size_t tile = first; tile <= last; tile += kTile) {
    const unsigned count = last + 1 - tile < kTile ? last + 1 - tile : kTile;
    const auto base = tile * stride + head * 64 + t;
    if constexpr (!Tiled) {
#pragma unroll 8
      for (unsigned i = 0; i < count; ++i)
        keys[i * kKeyStride + t] = LoadPair(k, base + i * stride);
      __syncthreads();
    }
    float s = -INFINITY;
    if (t < count) {
      float dot = 0;
#pragma clang loop unroll_count(Tiled ? 16 : 8)
      for (unsigned d = 0; d < 64; ++d) {
        __half2 packed;
        if constexpr (Tiled) {
          const auto index = KeyOffset<Draft>(static_cast<unsigned>(tile) + t,
                                              head * 128 + 2 * d);
          packed = k[index / 2];
        } else {
          packed = keys[t * kKeyStride + d];
        }
        const float2 pair = __half22float2(packed);
        dot += query[2 * d] * pair.x;
        dot += query[2 * d + 1] * pair.y;
      }
      s = dot * scale;
    }
    scores[t] = s;
    __syncthreads();
    const float next = fmaxf(m, ReduceTile<true>(scores, t % 32));
    probabilities[t] = t < count ? expf(s - next) : 0.F;
    __syncthreads();
    const float alpha = expf(m - next);
    sum = sum * alpha + ReduceTile<false>(probabilities, t % 32);
    float weighted0 = 0, weighted1 = 0;
#pragma unroll 8
    for (unsigned i = 0; i < count; ++i) {
      const float2 pair = __half22float2(LoadPair(v, base + i * stride));
      weighted0 += probabilities[i] * pair.x;
      weighted1 += probabilities[i] * pair.y;
    }
    acc0 = acc0 * alpha + weighted0;
    acc1 = acc1 * alpha + weighted1;
    m = next;
    // Both waves finish consuming keys before the scores barrier. The next
    // tile cannot overwrite probabilities before its own scores barrier.
  }
  out[offset + 2 * t] = acc0 / sum;
  out[offset + 2 * t + 1] = acc1 / sum;
}

// Diagnostic only (gguf_ops.hpp, AttentionLlamaCpuF16): llama.cpp's CPU
// flash attention with a binary16 cache, as in ggml-cpu ops.cpp
// ggml_compute_forward_flash_attn_ext_f16_one_chunk: q rounded to binary16,
// one key at a time in order, running max M and sum S in FP32, the value
// accumulator VKQ16 kept in binary16 (rounded after every scale and every
// multiply-add), out = VKQ16 * (1 / S). One work-group per (row, query
// head), blockDim.x == dim, a fixed tree for the q.k dot.
__global__ void AttentionLlamaCpuF16Kernel(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    std::size_t start, std::size_t q_heads, std::size_t kv_heads,
    std::size_t dim, std::size_t window, float scale) {
  __shared__ float reduce[256];
  const std::size_t r = blockIdx.x;
  const std::size_t h = blockIdx.y;
  const std::size_t t = threadIdx.x;
  const std::size_t position = start + r;
  const std::size_t kv = h / (q_heads / kv_heads);
  const std::size_t width = kv_heads * dim;
  const std::size_t first = gguf_plan::FirstKey(position, window);
  const float qv =
      __half2float(__float2half_rn(q[(r * q_heads + h) * dim + t]));
  float m = -INFINITY;
  float s_sum = 0.0F;
  __half acc = __float2half_rn(0.0F);
  for (std::size_t key = first; key <= position; ++key) {
    reduce[t] = qv * __half2float(k_cache[key * width + kv * dim + t]);
    __syncthreads();
    for (std::size_t half = blockDim.x / 2; half > 0; half >>= 1) {
      if (t < half)
        reduce[t] = reduce[t] + reduce[t + half];
      __syncthreads();
    }
    const float s = reduce[0] * scale;
    __syncthreads();
    const float m_old = m;
    float ms = 1.0F;
    float vs = 1.0F;
    if (s > m) {
      m = s;
      ms = expf(m_old - m);
      acc = __float2half_rn(__half2float(acc) * ms);
    } else {
      vs = expf(s - m);
    }
    const float value = __half2float(v_cache[key * width + kv * dim + t]);
    acc = __float2half_rn(__half2float(acc) + value * vs);
    s_sum = s_sum * ms + vs;
  }
  out[(r * q_heads + h) * dim + t] = __half2float(acc) * (1.0F / s_sum);
}

__device__ std::size_t PointIndex() {
  return (static_cast<std::size_t>(blockIdx.y) * gridDim.x + blockIdx.x) *
             blockDim.x +
         threadIdx.x;
}

__global__ void SigmoidMulKernel(float* values, const float* gate,
                                 std::size_t count) {
  const auto i = PointIndex();
  if (i < count)
    values[i] = values[i] * (1.0F / (1.0F + expf(-gate[i])));
}

__global__ void SwiGluKernel(float* gate, const float* up, std::size_t count) {
  const auto i = PointIndex();
  if (i < count) {
    const float x = gate[i];
    gate[i] = (x / (1.0F + expf(-x))) * up[i];
  }
}

__global__ void AddKernel(float* inout, const float* other, std::size_t count) {
  const auto i = PointIndex();
  if (i < count)
    inout[i] = inout[i] + other[i];
}

__device__ float ApplySoftcap(float value, float scale, float cap,
                              float inverse_cap) {
  float z = value * scale;
  if (cap != 0.0F) {
    z = z * inverse_cap;
    z = tanhf(z);
    z = z * cap;
  }
  return z;
}

__global__ void SoftcapKernel(float* values, std::size_t count, float scale,
                              float cap, float inverse_cap) {
  const auto i = PointIndex();
  if (i >= count)
    return;
  values[i] = ApplySoftcap(values[i], scale, cap, inverse_cap);
}

__global__ void SoftmaxRowsKernel(float* values, std::size_t width) {
  __shared__ float scratch[kRowThreads];
  __shared__ double sums[kRowThreads];
  float* x = values + blockIdx.x * width;
  const unsigned t = threadIdx.x;
  float best = -INFINITY;
  for (std::size_t i = t; i < width; i += blockDim.x)
    best = fmaxf(best, x[i]);
  scratch[t] = best;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s)
      scratch[t] = fmaxf(scratch[t], scratch[t + s]);
    __syncthreads();
  }
  const float maximum = scratch[0];
  double sum = 0.0;
  for (std::size_t i = t; i < width; i += blockDim.x) {
    const float e = expf(x[i] - maximum);
    x[i] = e;
    sum += static_cast<double>(e);
  }
  const double total = BlockSumDouble(sum, sums);
  const float inverse = static_cast<float>(1.0 / total);
  for (std::size_t i = t; i < width; i += blockDim.x)
    x[i] = x[i] * inverse;
}

struct LogitWinner {
  float score;
  int id;
};

constexpr int kNoWinnerId = std::numeric_limits<int>::max();

__device__ LogitWinner BetterLogit(LogitWinner a, LogitWinner b) {
  return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}

__device__ LogitWinner WaveLogitWinner(LogitWinner x) {
#pragma unroll
  for (int step = 16; step; step /= 2)
    x = BetterLogit(
        x, {__shfl_xor(x.score, step, 32), __shfl_xor(x.id, step, 32)});
  return x;
}

__device__ LogitWinner BlockLogitWinner(LogitWinner x) {
  __shared__ LogitWinner shared[8];
  const unsigned t = threadIdx.x;
  x = WaveLogitWinner(x);
  if (!(t % 32))
    shared[t / 32] = x;
  __syncthreads();
  // Repeat the eight wave winners to fill a wave. Only lane zero writes.
  return WaveLogitWinner(shared[t % 8]);
}

// Reduce disjoint vocabulary tiles, then their winners. Resolve ties
// on the final rounded softcap values.
constexpr unsigned kArgmaxItems = 16;
static_assert(kRowThreads == 256);

__global__ void SplitArgmax(const float* values, unsigned width,
                            unsigned stride, float scale, float cap,
                            float inverse, LogitWinner* temp) {
  const float* row = values + blockIdx.y * stride;
  const unsigned tile = blockIdx.x * kRowThreads * kArgmaxItems + threadIdx.x;
  LogitWinner best{-INFINITY, kNoWinnerId};
#pragma unroll
  for (unsigned j = 0; j < kArgmaxItems; ++j) {
    const unsigned i = tile + kRowThreads * j;
    if (i < width) {
      float z = ApplySoftcap(row[i], scale, cap, inverse);
      // NaN at zero must win and can be represented as +infinity
      // since no earlier id can tie it.
      if (!i && isnan(z))
        z = INFINITY;
      best = BetterLogit(best, {z, static_cast<int>(i)});
    }
  }
  best = BlockLogitWinner(best);
  if (!threadIdx.x)
    temp[blockIdx.y * gridDim.x + blockIdx.x] = best;
}

__global__ void MergeArgmax(const LogitWinner* temp, unsigned count, int* ids) {
  LogitWinner best{-INFINITY, kNoWinnerId};
  for (unsigned i = threadIdx.x; i < count; i += kRowThreads)
    best = BetterLogit(best, temp[blockIdx.x * count + i]);
  best = BlockLogitWinner(best);
  if (!threadIdx.x)
    ids[blockIdx.x] = best.id;
}

__global__ void ArgmaxRowsKernel(const float* values, std::size_t stride,
                                 std::size_t width, std::int32_t* out) {
  __shared__ float best_value[kRowThreads];
  __shared__ std::int32_t best_index[kRowThreads];
  const float* x = values + blockIdx.x * stride;
  const unsigned t = threadIdx.x;
  float value = -INFINITY;
  std::int32_t index = -1;
  for (std::size_t i = t; i < width; i += blockDim.x) {
    // Match the host's strict comparison even if a logit is NaN. A NaN
    // at index zero stays the winner; later NaNs never replace a value.
    if (i == 0 || x[i] > value || (index < 0 && x[i] == value)) {
      value = x[i];
      index = static_cast<std::int32_t>(i);
    }
  }
  best_value[t] = value;
  best_index[t] = index;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) {
      const float other = best_value[t + s];
      const std::int32_t other_index = best_index[t + s];
      if (other_index >= 0 &&
          (best_index[t] < 0 || other > best_value[t] ||
           (other == best_value[t] && other_index < best_index[t]))) {
        best_value[t] = other;
        best_index[t] = other_index;
      }
    }
    __syncthreads();
  }
  if (t == 0)
    out[blockIdx.x] = best_index[0];
}

// Diagnostic only (see gguf_ops.hpp, Q8KRoundTrip): one work-group per
// (256-value block, row), one value per thread. ggml quantize_row_q8_K_ref:
// the value of largest magnitude (first on ties) gives iscale = -127 / max,
// q = nearest (half to even) of iscale * x capped at 127, d = 1 / iscale.
__global__ void Q8KRoundTripKernel(const float* in, float* out,
                                   std::size_t width) {
  __shared__ float best_abs[256];
  __shared__ float best_value[256];
  __shared__ unsigned best_at[256];
  const unsigned t = threadIdx.x;
  const std::size_t at = blockIdx.y * width + blockIdx.x * 256 + t;
  const float x = in[at];
  best_abs[t] = fabsf(x);
  best_value[t] = x;
  best_at[t] = t;
  __syncthreads();
  for (unsigned s = 128; s > 0; s >>= 1) {
    if (t < s) {
      const float other = best_abs[t + s];
      if (other > best_abs[t] ||
          (other == best_abs[t] && best_at[t + s] < best_at[t])) {
        best_abs[t] = other;
        best_value[t] = best_value[t + s];
        best_at[t] = best_at[t + s];
      }
    }
    __syncthreads();
  }
  if (best_abs[0] == 0.F) {
    out[at] = 0.F;
    return;
  }
  const float iscale = -127.F / best_value[0];
  const int q = min(127, static_cast<int>(rintf(iscale * x)));
  out[at] = (1.F / iscale) * static_cast<float>(q);
}

dim3 PointGrid(std::size_t count) {
  const auto grid = native::PointwiseLaunchGrid(count, kPointThreads);
  return dim3(grid.x, grid.y);
}

}  // namespace

void EmbedRows(QuantType type, const void* table, std::size_t row_bytes,
               const std::uint32_t* ids, float* out, std::size_t rows,
               std::size_t width, float eps, hipStream_t stream) {
  if (!rows)
    return;
  if (width % 16)
    throw std::invalid_argument("Muse-Glimmer GGUF: embedding width % 16");
  EmbedRowsKernel<<<rows, kRowThreads, 0, stream>>>(
      type, static_cast<const char*>(table), row_bytes, ids, out, width, eps);
  CheckLaunch("embedding");
}

void GatherRows(QuantType type, const void* table, std::size_t row_bytes,
                const std::uint32_t* ids, float* out, std::size_t rows,
                std::size_t width, hipStream_t stream) {
  if (!rows)
    return;
  if (width % 16)
    throw std::invalid_argument("Muse-Glimmer GGUF: embedding width % 16");
  GatherRowsKernel<<<rows, kRowThreads, 0, stream>>>(
      type, static_cast<const char*>(table), row_bytes, ids, out, width);
  CheckLaunch("gather rows");
}

void GatherDraftRows(const GgufDeviceTensor& table, std::uint32_t anchor,
                     std::uint32_t mask, float* out, std::size_t rows,
                     hipStream_t stream) {
  if (!table.data || !out || !rows || rows > gguf_plan::kGroupRows ||
      !table.cols || table.cols % 16 || !IsBlockType(table.type) ||
      table.layout != GgufLayout::kCanonical || anchor >= table.rows ||
      mask >= table.rows || table.row_bytes != RowBytes(table.type, table.cols))
    throw std::invalid_argument("DFlash: invalid embedding gather");
  GatherRowsKernel<<<rows, kRowThreads, 0, stream>>>(
      table.type, static_cast<const char*>(table.data), table.row_bytes,
      DraftIds{anchor, mask}, out, table.cols);
  CheckLaunch("gather draft block");
}

void DequantizeRows(QuantType type, const void* matrix, std::size_t row_bytes,
                    std::size_t first, std::size_t rows, std::size_t width,
                    float* out, hipStream_t stream) {
  if (!rows)
    return;
  if (width % 16)
    throw std::invalid_argument("Muse-Glimmer GGUF: row width % 16");
  DequantizeRowsKernel<<<rows, kRowThreads, 0, stream>>>(
      type, static_cast<const char*>(matrix), row_bytes, first, out, width);
  CheckLaunch("dequantize");
}

void RmsNorm(const float* in, const float* weight, float* out, std::size_t rows,
             std::size_t width, float eps, hipStream_t stream) {
  if (!rows)
    return;
  RmsNormKernel<false><<<rows, kRowThreads, 0, stream>>>(in, weight, out, width,
                                                         eps, nullptr, 0);
  CheckLaunch("rms norm");
}

void PostNormAdd(const float* branch, const float* weight, float* residual,
                 std::size_t rows, std::size_t width, float eps,
                 hipStream_t stream, float* tap, std::size_t tap_stride) {
  if (!rows)
    return;
  if (tap)
    RmsNormKernel<true, true><<<rows, kRowThreads, 0, stream>>>(
        branch, weight, residual, width, eps, tap, tap_stride);
  else
    RmsNormKernel<true><<<rows, kRowThreads, 0, stream>>>(
        branch, weight, residual, width, eps, nullptr, 0);
  CheckLaunch("post norm and residual");
}

void HeadRmsNorm(float* values, const float* weight, std::size_t rows,
                 std::size_t heads, std::size_t dim, std::size_t row_stride,
                 float eps, hipStream_t stream) {
  if (!rows)
    return;
  HeadRmsNormKernel<<<dim3(rows, heads), kHeadThreads, 0, stream>>>(
      values, weight, heads, dim, row_stride, eps);
  CheckLaunch("head norm");
}

void RopeNorm(float* q, float* k, std::size_t rows, std::size_t q_heads,
              std::size_t k_heads, std::size_t dim, std::size_t start,
              const float* cosines, const float* sines, hipStream_t stream) {
  if (!rows)
    return;
  RopeNormKernel<<<dim3(rows, q_heads), 64, 0, stream>>>(q, q_heads, dim, start,
                                                         cosines, sines);
  RopeNormKernel<<<dim3(rows, k_heads), 64, 0, stream>>>(k, k_heads, dim, start,
                                                         cosines, sines);
  CheckLaunch("rope");
}

void PrepareHeads128(float* q, const float* k, const float* v,
                     const float* q_weight, const float* k_weight,
                     void* k_cache, void* v_cache, std::size_t rows,
                     std::size_t start, float eps, const float* cosines,
                     const float* sines, hipStream_t stream, bool tiled_keys) {
  if (!rows)
    return;
  const dim3 grid(rows, 34);
  auto* kc = static_cast<__half*>(k_cache);
  auto* vc = static_cast<__half*>(v_cache);
  if (cosines)
    PrepareHeads128Kernel<true>
        <<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, kc, vc, start,
                                  eps, cosines, sines, tiled_keys);
  else
    PrepareHeads128Kernel<false>
        <<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, kc, vc, start,
                                  eps, nullptr, nullptr, tiled_keys);
  CheckLaunch("target head norms, rotation and cache write");
}

void WriteKv(const float* k, const float* v, void* k_cache, void* v_cache,
             std::size_t rows, std::size_t width, std::size_t start, bool fp32,
             hipStream_t stream, bool tiled_keys) {
  const auto count = rows * width;
  if (!count)
    return;
  if (tiled_keys && (fp32 || (width != 256 && width != 1024)))
    throw std::invalid_argument("Muse-Glimmer unsupported tiled key cache");
  WriteKvKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(
      k, v, k_cache, v_cache, count, start * width, fp32,
      tiled_keys ? static_cast<unsigned>(width) : 0U);
  CheckLaunch("write kv");
}

void WriteGlobalKv(const float* k, const float* v, void* keys, void* values,
                   std::size_t rows, std::size_t start, hipStream_t stream) {
  if (!rows)
    return;
  PackGlobalKv<<<dim3(rows, 2), 256, 0, stream>>>(
      k, v, static_cast<KvGroup*>(keys), static_cast<KvGroup*>(values), start);
  CheckLaunch("pack global Q4 KV");
}

void GlobalKvAttention(const float* q, const void* keys, const void* values,
                       float* out, std::size_t rows, std::size_t start,
                       float scale, hipStream_t stream) {
  if (!rows)
    return;
  constexpr auto bytes = kTile * kKeyStride * sizeof(__half2);
  Attention128Kernel<false><<<dim3(rows, 32), kTile, bytes, stream>>>(
      q, static_cast<const KvGroup*>(keys), static_cast<const KvGroup*>(values),
      out, start, 0, scale, 0);
  CheckLaunch("global Q4 KV attention");
}

void TiledAttention128(const float* q, const void* keys, const void* values,
                       float* out, std::size_t rows, std::size_t start,
                       std::size_t window, float scale, hipStream_t stream,
                       std::optional<std::size_t> block_end) {
  if (!rows)
    return;
  const dim3 grid(static_cast<unsigned>(rows), 32);
  const auto* k = static_cast<const __half2*>(keys);
  const auto* v = static_cast<const __half2*>(values);
  const bool parallel = rows <= 5 && start >= 255 && (!window || window >= 256);
  if (block_end) {
    if (parallel && rows >= 2)
      ParallelAttention128<4, true><<<grid, 4 * kTile, 0, stream>>>(
          q, k, v, out, start, window, scale, *block_end);
    else
      Attention128Kernel<true, true><<<grid, kTile, 0, stream>>>(
          q, k, v, out, start, window, scale, *block_end);
  } else if (parallel) {
    if (rows <= 2)
      ParallelAttention128<8><<<grid, 8 * kTile, 0, stream>>>(
          q, k, v, out, start, window, scale, 0);
    else
      ParallelAttention128<4><<<grid, 4 * kTile, 0, stream>>>(
          q, k, v, out, start, window, scale, 0);
  } else if (rows == 64)
    PrefillAttention128<<<dim3(64, 32 / kPrefillHeads), 32, 0, stream>>>(
        q, k, v, out, start, window, scale);
  else
    Attention128Kernel<false, true>
        <<<grid, kTile, 0, stream>>>(q, k, v, out, start, window, scale, 0);
  CheckLaunch("tiled FP16 attention");
}

bool TryAttention128(const float* q, const void* k_cache, const void* v_cache,
                     float* out, std::size_t rows, std::size_t start,
                     std::size_t window, float scale, hipStream_t stream,
                     std::optional<std::size_t> block_end) {
  if (reinterpret_cast<std::uintptr_t>(k_cache) % alignof(__half2) ||
      reinterpret_cast<std::uintptr_t>(v_cache) % alignof(__half2))
    return false;
  if (!rows)
    return true;
  const dim3 grid(static_cast<unsigned>(rows), 32);
  constexpr auto bytes = kTile * kKeyStride * sizeof(__half2);
  const auto* k = static_cast<const __half2*>(k_cache);
  const auto* v = static_cast<const __half2*>(v_cache);
  if (block_end)
    Attention128Kernel<true><<<grid, kTile, bytes, stream>>>(
        q, k, v, out, start, window, scale, *block_end);
  else
    Attention128Kernel<false>
        <<<grid, kTile, bytes, stream>>>(q, k, v, out, start, window, scale, 0);
  CheckLaunch("attention128");
  return true;
}

void Attention(const float* q, const void* k_cache, const void* v_cache,
               float* out, std::size_t rows, std::size_t start,
               std::size_t q_heads, std::size_t kv_heads, std::size_t dim,
               std::size_t window, float scale, bool fp32, hipStream_t stream) {
  if (!fp32 && dim == 128 && q_heads == 32 && kv_heads == 2 &&
      TryAttention128(q, k_cache, v_cache, out, rows, start, window, scale,
                      stream))
    return;
  AttentionGeneric(q, k_cache, v_cache, out, rows, start, q_heads, kv_heads,
                   dim, window, scale, fp32, stream);
}

void AttentionGeneric(const float* q, const void* k_cache, const void* v_cache,
                      float* out, std::size_t rows, std::size_t start,
                      std::size_t q_heads, std::size_t kv_heads,
                      std::size_t dim, std::size_t window, float scale,
                      bool fp32, hipStream_t stream) {
  if (!rows)
    return;
  if (dim < kTile || dim > 256 || dim % 32 || q_heads % kv_heads)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF attention: head size must be 64..256 and a "
        "multiple of 32, query heads a multiple of key heads");
  const std::size_t shared =
      (dim + kTile * (dim + 1) + 2 * kTile) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(q_heads));
  if (fp32)
    AttentionKernel<true><<<grid, dim, shared, stream>>>(
        q, k_cache, v_cache, out, start, q_heads, kv_heads, dim, window, scale);
  else
    AttentionKernel<false><<<grid, dim, shared, stream>>>(
        q, k_cache, v_cache, out, start, q_heads, kv_heads, dim, window, scale);
  CheckLaunch("attention");
}

void AttentionLlamaCpuF16(const float* q, const void* k_cache,
                          const void* v_cache, float* out, std::size_t rows,
                          std::size_t start, std::size_t q_heads,
                          std::size_t kv_heads, std::size_t dim,
                          std::size_t window, float scale, hipStream_t stream) {
  if (!rows)
    return;
  if (dim > 256 || (dim & (dim - 1)) || q_heads % kv_heads)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF llama.cpp attention emulation: head size must be a "
        "power of two up to 256");
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(q_heads));
  AttentionLlamaCpuF16Kernel<<<grid, static_cast<unsigned>(dim), 0, stream>>>(
      q, static_cast<const __half*>(k_cache),
      static_cast<const __half*>(v_cache), out, start, q_heads, kv_heads, dim,
      window, scale);
  CheckLaunch("llama.cpp attention emulation");
}

void SigmoidMul(float* values, const float* gate, std::size_t count,
                hipStream_t stream) {
  if (!count)
    return;
  SigmoidMulKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(values, gate,
                                                                   count);
  CheckLaunch("sigmoid gate");
}

void SwiGlu(float* gate, const float* up, std::size_t count,
            hipStream_t stream) {
  if (!count)
    return;
  SwiGluKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(gate, up, count);
  CheckLaunch("swiglu");
}

void Add(float* inout, const float* other, std::size_t count,
         hipStream_t stream) {
  if (!count)
    return;
  AddKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(inout, other,
                                                            count);
  CheckLaunch("add");
}

void Softcap(float* values, std::size_t count, float scale, float cap,
             hipStream_t stream) {
  if (!count)
    return;
  const float inverse = cap != 0.0F ? 1.0F / cap : 0.0F;
  SoftcapKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(
      values, count, scale, cap, inverse);
  CheckLaunch("softcap");
}

void SoftmaxRows(float* values, std::size_t rows, std::size_t width,
                 hipStream_t stream) {
  if (!rows)
    return;
  SoftmaxRowsKernel<<<rows, kRowThreads, 0, stream>>>(values, width);
  CheckLaunch("softmax");
}

void ArgmaxRows(const float* values, std::size_t rows, std::size_t stride,
                std::size_t width, std::int32_t* out, hipStream_t stream) {
  if (!rows)
    return;
  ArgmaxRowsKernel<<<rows, kRowThreads, 0, stream>>>(values, stride, width,
                                                     out);
  CheckLaunch("argmax");
}

void SoftcapArgmaxRows(float* values, std::size_t rows, std::size_t stride,
                       std::size_t width, float scale, float cap, void* scratch,
                       std::size_t bytes, std::int32_t* ids,
                       hipStream_t stream) {
  if (!rows)
    return;
  constexpr auto tile = kArgmaxItems * kRowThreads;
  if (!width || width > stride ||
      width > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("invalid verification vocabulary");
  const auto count = (width + tile - 1) / tile;
  if (!scratch || width <= tile || count > bytes / sizeof(LogitWinner) / rows ||
      stride > std::numeric_limits<unsigned>::max() / rows) {
    Softcap(values, rows * stride, scale, cap, stream);
    ArgmaxRows(values, rows, stride, width, ids, stream);
    return;
  }
  auto* winners = static_cast<LogitWinner*>(scratch);
  const float inverse = cap != 0.0F ? 1.0F / cap : 0.0F;
  const auto tiles = static_cast<unsigned>(count);
  SplitArgmax<<<dim3(tiles, static_cast<unsigned>(rows)), kRowThreads, 0,
                stream>>>(values, static_cast<unsigned>(width),
                          static_cast<unsigned>(stride), scale, cap, inverse,
                          winners);
  CheckLaunch("softcap tile winners");
  MergeArgmax<<<rows, kRowThreads, 0, stream>>>(winners, tiles, ids);
  CheckLaunch("softcap row winners");
}

namespace {
// At most 78 uniform groups in a 1.5 target row. A workgroup reads an
// entire row before any writes to the same storage. Each group consumes
// 136 of its original 144 bytes, leaving the row stride and claim intact.
constexpr unsigned kCompactGroups = 19968 / 256;
__global__ void CompactQ4(kq::Q4KBlock* src, unsigned groups) {
  auto* row = src + blockIdx.x * groups;
  const unsigned t = threadIdx.x;
  __shared__ float2 factors[kCompactGroups];
  __shared__ uint4 payload[kCompactGroups * 8];
  for (unsigned j = t; j < groups * 8; j += blockDim.x)
    payload[j] = reinterpret_cast<const uint4*>(row[j / 8].qs)[j % 8];
  if (t < groups) {
    const auto& b = row[t];
    factors[t] = {kq::KqHalfToFloat(b.d) * float(b.scales[0] & 63u),
                  kq::KqHalfToFloat(b.dmin) * float(b.scales[4] & 63u)};
  }
  __syncthreads();
  for (unsigned j = t; j < groups * 8; j += blockDim.x)
    reinterpret_cast<uint4*>(row)[j] = payload[j];
  if (t < groups)
    reinterpret_cast<float2*>(row)[groups * 16 + t] = factors[t];
}

// One wave per output, preserving every sub16 product, activation sum
// and descending butterfly from the canonical GEMV.
template<bool Compact>
__global__ __launch_bounds__(128) void UniformQ4Gemv(const kq::Q4KBlock* w,
                                                     const float* x, float* y,
                                                     unsigned k) {
  // Match the contraction policy of the vendored single-row GEMV.
#pragma clang fp contract(on)
  const unsigned lane = threadIdx.x % 32;
  const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
  float total = 0.F;
  for (unsigned sub = lane; sub < k / 16; sub += 32) {
    kq::QuantSub16 block;
    if constexpr (Compact)
      kq::DecodeCompactQ4(w, row * (k / 256) * sizeof(kq::Q4KBlock), k, sub,
                          block);
    else
      kq::DecodeQuantSub16<true, true>(kq::GgmlType::kQ4_K, w + row * (k / 256),
                                       sub, block);
    float dot = 0.F, sum = 0.F;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
      const auto v = x[sub * 16 + j];
      sum += v;
      dot += float(block.q[j]) * v;
    }
    total += block.scale * dot - block.offset * sum;
  }
  for (int off = 16; off; off /= 2)
    total += __shfl_xor(total, off);
  if (!lane)
    y[row] = total;
}

// The shape checks of every K-quant launch (the kernels index in 32 bits).
void CheckKQuantShape(QuantType type, std::size_t m, std::size_t k) {
  if (!IsBlockType(type))
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: the K-quant product takes block formats only");
  const auto row_bytes = RowBytes(type, k);
  constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
  if (!row_bytes || !m || m > limit / row_bytes || m > limit / 64 ||
      k > limit / 64)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: K-quant product shape outside 32-bit indexing");
}

bool CompactShape(const void* w, QuantType type, std::size_t m, std::size_t k) {
  return w && reinterpret_cast<std::uintptr_t>(w) % 16 == 0 &&
         type == QuantType::kQ4_K && m && m <= 19968 && m % 16 == 0 &&
         (k == 4096 || k == 6656 || k == 19968);
}

// A compact layer cannot fall back to a reader of canonical GGUF bytes.
void CheckLayout(GgufLayout layout, bool uniform_q4, const void* w,
                 QuantType type, std::size_t m, std::size_t k) {
  if (layout == GgufLayout::kCanonical)
    return;
  if (layout != GgufLayout::kCompact || !uniform_q4 ||
      !CompactShape(w, type, m, k))
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: invalid FP32 weight layout");
}
}  // namespace

void ProjectAttention(const std::array<GgufDeviceTensor, 4>& weights,
                      const float* input, const std::array<float*, 4>& outputs,
                      std::size_t width, hipStream_t stream) {
  kq::AttentionQ4 a;
  for (unsigned i = 0; i < 4; ++i) {
    const auto& w = weights[i];
    if (w.layout != GgufLayout::kCompact ||
        !CompactShape(w.data, w.type, w.rows, w.cols) || w.cols != a.kInput ||
        w.rows != (i < 2 ? a.kQuery : a.kKey) ||
        w.row_bytes != RowBytes(w.type, w.cols) || !outputs[i] || !input)
      throw std::invalid_argument("invalid compact attention projection");
    a.weights[i] = w.data;
    a.outputs[i] = outputs[i];
  }
  if (width == 16 || width == 64)
    kq::LaunchAttentionQ4Full(a, input, width == 64, stream);
  else if (width == 4 || width == 5 || width == 8 || width == 9)
    kq::LaunchAttentionQ4Rows(a, input, width, stream);
  else
    throw std::invalid_argument("invalid compact attention width");
  CheckLaunch("grouped attention projections");
}

void ProjectSwiGlu(const GgufDeviceTensor& gate, const GgufDeviceTensor& up,
                   const float* input, float* output, std::size_t width,
                   hipStream_t stream) {
  if (!input || reinterpret_cast<std::uintptr_t>(input) % 16 || !output)
    throw std::invalid_argument("invalid compact SwiGLU buffers");
  for (const auto* w : {&gate, &up}) {
    if (w->layout != GgufLayout::kCompact || w->rows != 19968 ||
        w->cols != 6656 || !CompactShape(w->data, w->type, w->rows, w->cols) ||
        w->row_bytes != RowBytes(w->type, w->cols))
      throw std::invalid_argument("invalid compact SwiGLU projection");
  }
  if (width == 16 || width == 64)
    kq::LaunchSwiGLUFull(gate.data, up.data, input, output, width == 64,
                         stream);
  else if (width == 4 || width == 5 || width == 8 || width == 9)
    kq::LaunchSwiGLURows(gate.data, up.data, input, output, width, stream);
  else
    throw std::invalid_argument("invalid compact SwiGLU width");
  CheckLaunch("compact SwiGLU projections");
}

void RepackCompact(void* data, const GgufDeviceTensor& t, hipStream_t stream) {
  CheckKQuantShape(t.type, t.rows, t.cols);
  if (t.data != data || t.layout != GgufLayout::kCanonical ||
      !CompactShape(data, t.type, t.rows, t.cols) ||
      t.row_bytes != RowBytes(t.type, t.cols))
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: invalid compact Q4_K layer");
  CompactQ4<<<t.rows, 256, 0, stream>>>(static_cast<kq::Q4KBlock*>(data),
                                        t.cols / 256);
  CheckLaunch("repack compact Q4_K");
}

void KQuantMatmul(QuantType type, const void* w, const float* x, float* y,
                  std::size_t m, std::size_t k, std::size_t rows, bool grouped,
                  hipStream_t stream, bool uniform_q4, GgufLayout layout) {
  CheckKQuantShape(type, m, k);
  CheckLayout(layout, uniform_q4, w, type, m, k);
  if (rows % gguf_plan::kGroupRows)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: K-quant product rows must be a multiple of 16");
  const auto kernel_type = ToKernelType(type);
  std::size_t done = 0;
  while (done < rows) {
    const bool four = grouped && rows - done >= 4 * gguf_plan::kGroupRows;
    const std::size_t groups = four ? 4 : 1;
    if (uniform_q4 && type == QuantType::kQ4_K)
      kq::LaunchUniformQ4Wave64(w, x + done * k, y + done * m, m, k, stream,
                                groups, layout == GgufLayout::kCompact);
    else
      kq::LaunchKQuantSixteenWave64(kernel_type, w, x + done * k, y + done * m,
                                    m, k, stream, groups);
    CheckLaunch("k-quant product");
    done += groups * gguf_plan::kGroupRows;
  }
}

// ---- M4 (verify) ----
void KQuantRows(QuantType type, const void* w, const float* x, float* y,
                std::size_t m, std::size_t k, std::size_t width,
                hipStream_t stream) {
  CheckKQuantShape(type, m, k);
  if (width != 4 && width != 8 &&
      !(type == QuantType::kQ4_K && (width == 5 || width == 9)))
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: unsupported narrow K-quant width for this type");
  kq::LaunchKQuantRowsWave64(ToKernelType(type), w, x, y, m, k, stream, width);
  CheckLaunch("narrow k-quant product");
}

void KQuantMatmul(QuantType type, const void* w, const float* x, float* y,
                  std::size_t m, std::size_t k, std::size_t rows,
                  const MatmulRoute& route, hipStream_t stream) {
  if (!rows)
    return;
  // The GEMV keeps the batch kernel's order (gguf_kquant_cpu; "GEMV bits
  // same" on the device; Q8_0 since 0.4.0). One Q8_0 row still takes the
  // narrow or the sixteen-row launch in this route (unchanged from M4).
  const bool gemv = route.gemv && type != QuantType::kQ8_0;
  const auto width = gguf_plan::LaunchWidth(rows, gemv, route.narrow, type);
  if (width >= gguf_plan::kGroupRows)
    return KQuantMatmul(type, w, x, y, m, k, gguf_plan::PaddedRows(rows),
                        route.grouped, stream, route.uniform_q4, route.layout);
  CheckLayout(route.layout, route.uniform_q4, w, type, m, k);
  const bool compact = route.layout == GgufLayout::kCompact;
  if (route.uniform_q4 && type == QuantType::kQ4_K && k % 512 == 0 &&
      (compact || width == 8 || width == 9 || (width == 1 && m % 4 == 0))) {
    CheckKQuantShape(type, m, k);
    if (width == 1) {
      const auto* blocks = static_cast<const kq::Q4KBlock*>(w);
      if (compact)
        UniformQ4Gemv<true><<<m / 4, 128, 0, stream>>>(blocks, x, y, k);
      else
        UniformQ4Gemv<false><<<m / 4, 128, 0, stream>>>(blocks, x, y, k);
    } else {
      kq::LaunchUniformRowsWave64(w, x, y, m, k, stream, width, compact);
    }
    return CheckLaunch("uniform Q4_K product");
  }
  if (width == 1)
    return Gemv(type, w, x, y, m, k, stream);
  KQuantRows(type, w, x, y, m, k, width, stream);
}
// ---- end M4 (verify) ----

void Gemv(QuantType type, const void* w, const float* x, float* y,
          std::size_t m, std::size_t k, hipStream_t stream) {
  kq::LaunchGEMV(w, ToKernelType(type), x, y, m, k, stream);
  CheckLaunch("gemv");
}

void Q8KRoundTrip(const float* in, float* out, std::size_t rows,
                  std::size_t width, hipStream_t stream) {
  if (!rows)
    return;
  if (width % 256)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: Q8_K round trip needs whole 256-value blocks");
  Q8KRoundTripKernel<<<dim3(static_cast<unsigned>(width / 256),
                            static_cast<unsigned>(rows)),
                       256, 0, stream>>>(in, out, width);
  CheckLaunch("q8_k round trip");
}

}  // namespace muse_glimmer::gguf_ops
