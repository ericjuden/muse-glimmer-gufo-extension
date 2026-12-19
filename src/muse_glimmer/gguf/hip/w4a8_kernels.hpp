// SPDX-License-Identifier: MIT
// Shared by the gfx1151 provider and standalone projection benchmark.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace muse_glimmer::w4a8 {

struct alignas(16) Q4 {
  _Float16 d, dmin;
  uint8_t scales[12];
  uint32_t qs[32];
};
static_assert(sizeof(Q4) == 144);

__device__ __forceinline__ int Dot4(unsigned a, unsigned b, int c) {
  return __builtin_amdgcn_sudot4(false, a, true, b, c, false);
}
// One workgroup computes a single token's scale. Keep input floats in
// registers while the waves reduce max(abs(x)). Eight sums per 256 inputs
// match the low/high nibble pairs consumed by the corresponding dot lanes.
template<int K, int T = 512>
__global__ void quant(const float* __restrict__ x, uint32_t* __restrict__ x8,
                      int* __restrict__ sums, float* __restrict__ scales) {
  const int b = blockIdx.x, t = threadIdx.x;
  x += b * K;
  x8 += b * K / 4;
  sums += b * K / 32;
  float m = 0;
  constexpr int n = (K + 4 * T - 1) / (4 * T);
  float4 values[n];
#pragma unroll
  for (int r = 0; r < n; r++) {
    const int i = t + r * T;
    float4 v = (i < K / 4) ? reinterpret_cast<const float4*>(x)[i]
                           : float4{0, 0, 0, 0};
    m = fmaxf(
        m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    values[r] = v;
  }
  for (int i = 16; i; i /= 2)
    m = fmaxf(m, __shfl_xor(m, i));
  __shared__ float mx[T / 32];
  if (!(t & 31))
    mx[t / 32] = m;
  __syncthreads();
  m = mx[t % (T / 32)];
  for (int i = T / 64; i; i /= 2)
    m = fmaxf(m, __shfl_xor(m, i));
  const float scale = (float)(_Float16)fmaxf(m / 127.f, 0x1p-24f);
  if (!t)
    scales[b] = scale;
#pragma unroll
  for (int r = 0; r < n; r++) {
    const int i = t + r * T;
    if (i < K / 4) {
      unsigned code = 0;
      float4 v = values[r];
      float z[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int a = 0; a < 4; a++) {
        int q = __float2int_rn(z[a] / scale);
        q = max(-127, min(127, q));
        code |= (unsigned(q) & 255u) << (a * 8);
      }
      x8[i] = code;
      int sum = Dot4(0x01010101u, code, 0);
      sum += __shfl_xor(sum, 1);
      sum += __shfl_xor(sum, 2);
      sum += __shfl_xor(sum, 8);
      if (!(t & 11))
        sums[(i / 16) * 2 + (i / 4) % 2] = sum;
    }
  }
}

// Four groups per wave, eight lanes per group. B is the token count
// and R is the number of output channels computed together. The minimum
// correction uses the sum of activation codes for the same 32 entries.
template<int B, int R>
__global__ __launch_bounds__(128) void dot(const Q4* __restrict__ w,
                                           const uint32_t* __restrict__ x8,
                                           const int* __restrict__ sums,
                                           const float* __restrict__ scales,
                                           float* __restrict__ out, int M,
                                           int K) {
  const int t = threadIdx.x, lane = t & 31, lg = lane % 8;
  const int row = (blockIdx.x * 4 + t / 32) * R;
  const int groups = K / 256;
  float acc[R][B] = {};
  for (int g = lane / 8; g < groups; g += 4) {
    uint4 ww[R];
    float d[R], mn[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      auto& blk = w[(row + r) * groups + g];
      ww[r] = reinterpret_cast<const uint4*>(blk.qs)[lg];
      d[r] = float(blk.d);
      mn[r] = float(blk.dmin) * (blk.scales[4] & 63u);
    }
#pragma unroll
    for (int b = 0; b < B; b++) {
      const int tile = (b * groups + g);
      const int p = tile * 16 + (lg / 2) * 4 + lg % 2;
      const uint4 lo = reinterpret_cast<const uint4*>(x8)[p];
      const uint4 hi = reinterpret_cast<const uint4*>(x8)[p + 2];
      const float sum = float(sums[tile * 8 + lg]);
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint4 a = ww[r];
        constexpr unsigned mask = 0x0f0f0f0fu;
        int z0 = Dot4(a.x & mask, lo.x, 0);
        int z1 = Dot4((a.x >> 4) & mask, hi.x, 0);
        z0 = Dot4(a.y & mask, lo.y, z0);
        z1 = Dot4((a.y >> 4) & mask, hi.y, z1);
        z0 = Dot4(a.z & mask, lo.z, z0);
        z1 = Dot4((a.z >> 4) & mask, hi.z, z1);
        z0 = Dot4(a.w & mask, lo.w, z0);
        z1 = Dot4((a.w >> 4) & mask, hi.w, z1);
        acc[r][b] += float(z0 + z1) * d[r] - sum * mn[r];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int b = 0; b < B; b++) {
      float s = acc[r][b];
      for (int i = 16; i; i /= 2)
        s += __shfl_xor(s, i);
      if (!lane)
        out[b * M + row + r] = s * scales[b];
    }
  }
}

}  // namespace muse_glimmer::w4a8
