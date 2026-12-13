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

#include "muse_glimmer/draft/hip/draft_ops.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"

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

}  // namespace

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
                    float scale, bool fp32, hipStream_t stream) {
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
