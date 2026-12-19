// Own work (MIT); see draft_ops.hpp. The attention kernel is the GGUF
// engine's (gguf/hip/gguf_ops.hip, this repository) with the causal end
// replaced by the block's last key: same tiles, same online softmax, same
// reduction order.
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "muse_glimmer/draft/dflash_files.hpp"
#include "muse_glimmer/draft/hip/draft_ops.hpp"
#include "muse_glimmer/draft/verification.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/hip/gguf_ops.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "third_party/gufo-qwen-kernels/quant_blocks.hpp"

namespace muse_glimmer::draft_ops {
namespace {

void CheckLaunch(const char* what) {
  const auto status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Muse-Glimmer DFlash kernel ") + what +
                             ": " + hipGetErrorString(status));
}

__global__ void RopeNeoxKernel(float* values, std::size_t dim,
                               std::size_t row_stride, std::size_t start,
                               const float* cosines, const float* sines) {
  const std::size_t r = blockIdx.x;
  const std::size_t h = blockIdx.y;
  const std::size_t half = dim / 2;
  float* x = values + r * row_stride + h * dim;
  const std::size_t position = start + r;
  for (std::size_t i = threadIdx.x; i < half; i += blockDim.x) {
    const float c = cosines[position * half + i];
    const float s = sines[position * half + i];
    const float x0 = x[i];
    const float x1 = x[i + half];
    x[i] = x0 * c - x1 * s;
    x[i + half] = x0 * s + x1 * c;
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

// One work-group per (row, query head); blockDim.x == dim (64..256).
template<bool Fp32>
__global__ void BlockAttentionKernel(const float* q, const void* k_cache,
                                     const void* v_cache, float* out,
                                     std::size_t start, std::size_t last_key,
                                     std::size_t q_heads, std::size_t kv_heads,
                                     std::size_t dim, std::size_t window,
                                     float scale) {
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
  for (std::size_t tile = first; tile <= last_key; tile += kTile) {
    const std::size_t n =
        last_key + 1 - tile < kTile ? last_key + 1 - tile : kTile;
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

// Meta's DFlash-2 stores the small projections and codebooks in BF16.
// One wave reuses four input rows across Columns weight rows. Each dot
// keeps its original sequence of FP32 additions and wave reduction.
using C = DflashConfig;
using Bf16 = std::uint16_t;
using numerics::ReadBf16;
constexpr unsigned kWave = 32;

__device__ float WaveSum(float x) {
  for (int d = 16; d; d >>= 1)
    x += __shfl_xor(x, d, kWave);
  return x;
}

template<unsigned Columns>
__global__ void Bf16ProjectionKernel(const Bf16* weights, const float* x,
                                     float* out, unsigned rows, unsigned width,
                                     unsigned outputs) {
  const unsigned lane = threadIdx.x % kWave;
  const unsigned col = (blockIdx.x * 4 + threadIdx.x / kWave) * Columns;
  const unsigned first = blockIdx.y * 4;
  if (col >= outputs)
    return;
  float acc[4][Columns] = {};
  for (unsigned j = lane; j < width; j += kWave) {
    float w[Columns];
#pragma unroll
    for (unsigned i = 0; i < Columns; ++i)
      w[i] = ReadBf16(weights[(col + i) * width + j]);
#pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
      if (first + r < rows) {
        const float h = x[(first + r) * width + j];
#pragma unroll
        for (unsigned i = 0; i < Columns; ++i)
          acc[r][i] += w[i] * h;
      }
    }
  }
#pragma unroll
  for (unsigned r = 0; r < 4; ++r) {
    if (first + r < rows) {
#pragma unroll
      for (unsigned i = 0; i < Columns; ++i) {
        const float dot = WaveSum(acc[r][i]);
        if (lane == 0)
          out[(first + r) * outputs + col + i] = dot;
      }
    }
  }
}

// Convolutions are local to the proposal block. Both sides of a branch
// reuse coefficients projected from that branch's pre-normalized input.
__global__ void ConvKernel(const float* x, const float* base,
                           const float* coeff, float* out, unsigned width,
                           unsigned side) {
  const unsigned row = blockIdx.y;
  const unsigned ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= width)
    return;
  const unsigned group = ch / C::kGroup;
  const unsigned groups = width / C::kGroup;
  float sum = 0;
  for (unsigned t = 0; t < C::kTaps && t <= row; ++t) {
    const unsigned k = side * C::kTaps + t;
    const float weight =
        base[k * width + ch] + coeff[(row * 2 * C::kTaps + k) * groups + group];
    sum += weight * x[(row - t) * width + ch];
  }
  out[row * width + ch] = sum;
}

struct Candidate {
  float score;
  int id;
};

__device__ Candidate Better(Candidate a, Candidate b) {
  return a.id == 0x7fffffff || b.score > a.score ||
                 (b.score == a.score && b.id < a.id)
             ? b
             : a;
}

__device__ Candidate WaveBest(Candidate a) {
  for (int d = 16; d; d >>= 1)
    a = Better(a, {__shfl_xor(a.score, d, kWave), __shfl_xor(a.id, d, kWave)});
  return a;
}

// Reduce the vocabulary in 2048-id tiles, then reduce their 16 winners
// using the same launch geometry. Each id participates in exactly one tile.
constexpr unsigned kThreads = 256;
constexpr unsigned kItems = 8;
constexpr unsigned kTileIds = kThreads * kItems;
constexpr unsigned kTiles = (C::kVocab + kTileIds - 1) / kTileIds;
static_assert(kTiles * C::kTopK <= kTileIds);
static_assert((kTiles + 1) * C::kTopK == kSelectorScratch);

__global__ void TopKernel(const float* logits, const int* ids, int* result) {
  const unsigned row = blockIdx.y;
  const unsigned t = threadIdx.x;
  const Candidate none{-INFINITY, 0x7fffffff};
  const unsigned count = ids ? kTiles * C::kTopK : C::kVocab;
  Candidate local[kItems];
#pragma unroll
  for (unsigned i = 0; i < kItems; ++i) {
    const unsigned j = blockIdx.x * kTileIds + t + i * kThreads;
    local[i] = none;
    if (j < count) {
      const int id = ids ? ids[row * count + j] : static_cast<int>(j);
      if (id >= 0 && id < static_cast<int>(C::kVocab))
        local[i] = {logits[row * C::kVocab + id], id};
    }
  }
  __shared__ Candidate shared[kThreads / kWave];
  for (unsigned k = 0; k < C::kTopK; ++k) {
    Candidate best = none;
#pragma unroll
    for (unsigned i = 0; i < kItems; ++i)
      best = Better(best, local[i]);
    best = WaveBest(best);
    if (t % kWave == 0)
      shared[t / kWave] = best;
    __syncthreads();
    best = WaveBest(t % kWave < kThreads / kWave ? shared[t % kWave] : none);
    __syncthreads();
    if (t == 0)
      result[(row * gridDim.x + blockIdx.x) * C::kTopK + k] = best.id;
#pragma unroll
    for (unsigned i = 0; i < kItems; ++i)
      if (local[i].id == best.id)
        local[i] = none;
  }
}

// In Q8_0 each lane addresses one signed code and shares a scale with its
// wave. Read only the selected rows, keeping both codebooks compressed.
template<bool Q8>
__device__ float ReadCode(const void* data, unsigned i) {
  if constexpr (Q8) {
    const auto& b = static_cast<const gufo_kernels::Q8_0Block*>(data)[i / 32];
    return gufo_kernels::KqHalfToFloat(b.d) * static_cast<float>(b.qs[i % 32]);
  }
  return ReadBf16(static_cast<const Bf16*>(data)[i]);
}

// Greedy walk: only the selected predecessor contributes to the next row.
// One wave per candidate computes its rank-256 interaction with the
// predecessor and the projected hidden state, then adds the raw head score.
template<bool Q8, bool Confidence = false>
__global__ void SelectKernel(const float* logits, const int* candidates,
                             const float* gate, const void* prev,
                             const void* next, int anchor, unsigned rows,
                             int* result) {
  __shared__ Candidate scores[C::kTopK];
  __shared__ int predecessor;
  const unsigned t = threadIdx.x;
  const unsigned lane = t % kWave;
  const unsigned k = t / kWave;
  if (t == 0)
    predecessor = anchor;
  __syncthreads();
  for (unsigned r = 0; r < rows; ++r) {
    const int id = candidates[r * C::kTopK + k];
    float sum = 0;
    for (unsigned j = lane; j < C::kRank; j += kWave)
      sum += (ReadCode<Q8>(prev, predecessor * C::kRank + j) *
              gate[r * C::kRank + j]) *
             ReadCode<Q8>(next, id * C::kRank + j);
    const float dot = WaveSum(sum);
    if (lane == 0)
      scores[k] = {logits[r * C::kVocab + id] + dot, id};
    __syncthreads();
    if (t == 0) {
      Candidate best = scores[0];
      bool valid = isfinite(best.score);
      for (unsigned j = 1; j < C::kTopK; ++j) {
        valid &= isfinite(scores[j].score);
        best = Better(best, scores[j]);
      }
      // Never use the error sentinel to index the codebook on the next
      // step. The host checks these IDs on the existing result transfer.
      predecessor = valid ? best.id : anchor;
      if constexpr (Confidence) {
        // Conditional on this row's selected predecessor. Subtract the
        // winning score to keep the sum in [1, kTopK] for finite inputs.
        float mass = 0;
        for (const auto& candidate : scores)
          mass += expf(candidate.score - best.score);
        result[r] = valid ? draft_verify::Pack(
                                static_cast<std::uint32_t>(best.id), 1.F / mass)
                          : -1;
      } else {
        result[r] = valid ? best.id : -1;
      }
    }
    __syncthreads();
  }
}

}  // namespace

void Bf16Projection(const void* weights, const float* x, float* out,
                    unsigned rows, unsigned width, unsigned outputs,
                    hipStream_t stream) {
  const auto launch = [&]<unsigned Columns>() {
    const unsigned cols = 4 * Columns;
    const dim3 grid((outputs + cols - 1) / cols, (rows + 3) / 4);
    Bf16ProjectionKernel<Columns><<<grid, 4 * kWave, 0, stream>>>(
        static_cast<const Bf16*>(weights), x, out, rows, width, outputs);
  };
  // The small selector projection needs enough waves to fill the device.
  // At eight rows four columns per wave was faster on gfx1151.
  if (outputs % 8 || outputs == C::kRank)
    launch.template operator()<1>();
  else if (rows == 8)
    launch.template operator()<4>();
  else
    launch.template operator()<8>();
  CheckLaunch("DFlash-2 projection");
}

void DynamicConv(const float* x, const float* base, const float* coeff,
                 float* out, unsigned rows, unsigned width, unsigned side,
                 hipStream_t stream) {
  ConvKernel<<<dim3((width + 255) / 256, rows), 256, 0, stream>>>(
      x, base, coeff, out, width, side);
  CheckLaunch("DFlash-2 convolution");
}

void Select(const float* logits, const float* gate, const void* prev,
            const void* next, int anchor, unsigned rows, int* scratch,
            int* result, hipStream_t stream, bool q8_codebooks,
            bool confidence) {
  if (q8_codebooks && confidence)
    throw std::invalid_argument("DFlash-2 confidence requires BF16 codebooks");
  int* candidates = scratch + rows * kTiles * C::kTopK;
  TopKernel<<<dim3(kTiles, rows), kThreads, 0, stream>>>(logits, nullptr,
                                                         scratch);
  CheckLaunch("DFlash-2 tile top-k");
  TopKernel<<<dim3(1, rows), kThreads, 0, stream>>>(logits, scratch,
                                                    candidates);
  CheckLaunch("DFlash-2 row top-k");
  if (q8_codebooks)
    SelectKernel<true><<<1, kWave * C::kTopK, 0, stream>>>(
        logits, candidates, gate, prev, next, anchor, rows, result);
  else if (confidence)
    SelectKernel<false, true><<<1, kWave * C::kTopK, 0, stream>>>(
        logits, candidates, gate, prev, next, anchor, rows, result);
  else
    SelectKernel<false><<<1, kWave * C::kTopK, 0, stream>>>(
        logits, candidates, gate, prev, next, anchor, rows, result);
  CheckLaunch("DFlash-2 selector");
}

void RopeNeox(float* values, std::size_t rows, std::size_t heads,
              std::size_t dim, std::size_t row_stride, std::size_t start,
              const float* cosines, const float* sines, hipStream_t stream) {
  if (!rows || !heads)
    return;
  if (dim % 2)
    throw std::invalid_argument("Muse-Glimmer DFlash RoPE: odd head size");
  RopeNeoxKernel<<<dim3(static_cast<unsigned>(rows),
                        static_cast<unsigned>(heads)),
                   64, 0, stream>>>(values, dim, row_stride, start, cosines,
                                    sines);
  CheckLaunch("rope");
}

void BlockAttention(const float* q, const void* k_cache, const void* v_cache,
                    float* out, std::size_t rows, std::size_t start,
                    std::size_t last_key, std::size_t q_heads,
                    std::size_t kv_heads, std::size_t dim, std::size_t window,
                    float scale, bool fp32, hipStream_t stream,
                    bool force_generic) {
  if (!rows)
    return;
  if (dim < kTile || dim > 256 || dim % 32 || !kv_heads || q_heads % kv_heads)
    throw std::invalid_argument(
        "Muse-Glimmer DFlash attention: head size must be 64..256 and a "
        "multiple of 32, query heads a multiple of key heads");
  if (last_key + 1 < start + rows)
    throw std::invalid_argument(
        "Muse-Glimmer DFlash attention: the block's keys are not cached");
  if (window && last_key - start >= window)
    throw std::invalid_argument(
        "Muse-Glimmer DFlash attention: block longer than the window");
  if (!force_generic && !fp32 && dim == 128 && q_heads == 32 && kv_heads == 8 &&
      gguf_ops::TryAttention128(q, k_cache, v_cache, out, rows, start, window,
                                scale, stream, last_key))
    return;
  const std::size_t shared =
      (dim + kTile * (dim + 1) + 2 * kTile) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(q_heads));
  if (fp32)
    BlockAttentionKernel<true><<<grid, dim, shared, stream>>>(
        q, k_cache, v_cache, out, start, last_key, q_heads, kv_heads, dim,
        window, scale);
  else
    BlockAttentionKernel<false><<<grid, dim, shared, stream>>>(
        q, k_cache, v_cache, out, start, last_key, q_heads, kv_heads, dim,
        window, scale);
  CheckLaunch("attention");
}

}  // namespace muse_glimmer::draft_ops
