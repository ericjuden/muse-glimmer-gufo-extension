// Vendored from Gufo v0.41.0 (commit 06aea4c2a05a199eb053e10a14ec6ee4b858673f,
// MIT, third_party/gufo-qwen-kernels/LICENSE):
//   src/families/qwen/kernels/small_batch_gemm.hpp (lines 27-78: the
//   butterfly reductions and the LDS tile barrier; lines 431-741:
//   kKQuantDistributedOutput and SmallBatchKQuantExactFp32GEMMKernel).
// Changes for the Muse-Glimmer extension: the BF16 and Q8_0-vector kernels
// and FitsSmallBatch32BitIndices removed (not used); the IQ4_XS terms of
// kKQuantDistributedOutput and kCompact removed (IQ4_XS is not compiled
// here; both are compile-time constants that are false for every format
// kept); namespace muse_glimmer::gufo_kernels; includes. UniformQ4 selects
// a verified constant-factor decode, CompactQ4 reads its repacked form.
// FullUniformTiles removes two tail branches for 512-column tiles. Both
// specializations use paired FMA where qualified. Attention selects one
// of four independent projections per workgroup.
// The local SwiGLU schedule pairs two separate compact matrices and uses
// the same rounded division as gguf_ops. Dot and reduction order stay fixed.
#ifndef MUSE_GLIMMER_GUFO_KERNELS_SMALL_BATCH_GEMM_HPP_
#define MUSE_GLIMMER_GUFO_KERNELS_SMALL_BATCH_GEMM_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "attention_q4.hpp"
#include "quant_ops.hpp"

namespace muse_glimmer::gufo_kernels {

// Immediate XOR masks avoid the lane-address calculation of __shfl_xor.
// Keep the descending butterfly order identical to scalar decoding.
template<int Offset = 16>
__device__ __forceinline__ float ReduceKQuantWave(float value) {
  const int other = __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, value),
                                                (Offset << 10) | 31);
  const float sum = value + __builtin_bit_cast(float, other);
  if constexpr (Offset > 1) {
    return ReduceKQuantWave<Offset / 2>(sum);
  } else {
    return sum;
  }
}

// Assign different token columns to the lanes as their K partials merge.
// Each output keeps the descending butterfly tree of scalar decoding, while
// successive stages need half as many shuffles and additions per lane.
template<std::size_t Columns, int Offset>
__device__ __forceinline__ float ReduceKQuantColumns(
    const float (&values)[Columns]) {
  static_assert(Columns > 0 && (Columns & (Columns - 1)) == 0);
  static_assert(Offset >= 0);
  static_assert(Columns == 1 ||
                Columns <= 2 * static_cast<std::size_t>(Offset));
  if constexpr (Columns > 1) {
    constexpr std::size_t kHalf = Columns / 2;
    const bool high = (threadIdx.x & static_cast<unsigned>(Offset)) != 0;
    float next[kHalf];
#pragma unroll
    for (std::size_t j = 0; j < kHalf; ++j) {
      const float own = high ? values[j + kHalf] : values[j];
      const float other = high ? values[j] : values[j + kHalf];
      const int partner = __builtin_amdgcn_ds_swizzle(
          __builtin_bit_cast(int, other), (Offset << 10) | 31);
      next[j] = own + __builtin_bit_cast(float, partner);
    }
    return ReduceKQuantColumns<kHalf, Offset / 2>(next);
  } else if constexpr (Offset > 0) {
    return ReduceKQuantWave<Offset>(values[0]);
  } else {
    return values[0];
  }
}

// These GEMMs exchange data through LDS only. Global inputs are read-only,
// and output stores follow the final tile. Complete LDS traffic and preserve
// compiler memory ordering without invalidating the global read cache.
__device__ __forceinline__ __attribute__((convergent)) void SyncKQuantTile() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// Wave64 groups of eight, fourteen or sixteen tokens distribute their stores.
template<std::size_t Batch, core::GgmlType WType,
         std::uint32_t HardwareWaveSize>
inline constexpr bool kKQuantDistributedOutput =
    HardwareWaveSize == 64 &&
    (Batch == 14 || Batch == 16 ||
     (Batch == 8 &&
      (WType == core::GgmlType::kQ4_K || WType == core::GgmlType::kQ5_K)));

template<std::uint32_t WavesPerBlock, std::size_t Batch,
         std::size_t RowsPerWave, core::GgmlType WType,
         std::size_t TilesPerStage = 1, std::uint32_t MinWaves = 12,
         std::size_t TokenGroups = 1, bool NarrowIndex = false,
         std::size_t TokensPerStep = Batch, std::uint32_t HardwareWaveSize = 32,
         std::uint32_t LogicalLanes = 32,
         bool DistributedOutput =
             kKQuantDistributedOutput<Batch, WType, HardwareWaveSize>,
         bool FusedSwiGLU = false, bool Ragged = false, bool UniformQ4 = false,
         bool FullUniformTiles = false, bool CompactQ4 = false,
         bool Attention = false>
__launch_bounds__(WavesPerBlock * 32, (MinWaves * 32 / HardwareWaveSize > 0
                                           ? MinWaves * 32 / HardwareWaveSize
                                           : 1)) __global__
    void SmallBatchKQuantExactFp32GEMMKernel(
        const void* __restrict__ w, const float* __restrict__ x,
        float* __restrict__ y, std::size_t wide_m, std::size_t wide_k,
        std::conditional_t<
            Attention, AttentionQ4,
            std::conditional_t<FusedSwiGLU, const void*, std::size_t>>
            args = {}) {
  static_assert(!UniformQ4 || WType == core::GgmlType::kQ4_K);
  static_assert(!CompactQ4 || (UniformQ4 && NarrowIndex));
  static_assert(!FullUniformTiles ||
                (UniformQ4 && LogicalLanes == 32 && TilesPerStage == 1));
  static_assert(TokensPerStep > 0 && Batch % TokensPerStep == 0);
  // Ragged launches stage zeros for, and never store, tokens at or beyond
  // valid_rows. Each token keeps its own partials, so real rows keep the bits
  // of a full-width launch.
  static_assert(!Ragged || (TokenGroups == 1 && !FusedSwiGLU));
  static_assert(HardwareWaveSize == 32 || HardwareWaveSize == 64);
  static_assert(LogicalLanes == 16 || LogicalLanes == 32);
  static_assert(LogicalLanes == 32 || TilesPerStage == 1);
  static_assert(!FusedSwiGLU ||
                (CompactQ4 && DistributedOutput && RowsPerWave % 2 == 0));
  // Sixteen-lane groups keep both original lane partials independently, then
  // combine them in the same descending butterfly order as scalar decoding.
  // Only the occupancy hint counts hardware waves.
  using Index = std::conditional_t<NarrowIndex, std::uint32_t, std::size_t>;
  Index m = static_cast<Index>(wide_m);
  Index block = blockIdx.x / TokenGroups;
  std::size_t valid_rows = 0;
  if constexpr (Attention) {
    static_assert(CompactQ4 && !Ragged && !FusedSwiGLU && LogicalLanes == 32);
    // Keep each matrix's tail in its own workgroup. All lanes select
    // the same pair of pointers before entering the original kernel.
    constexpr Index rows = WavesPerBlock * RowsPerWave;
    constexpr Index q = (AttentionQ4::kQuery + rows - 1) / rows;
    constexpr Index k = (AttentionQ4::kKey + rows - 1) / rows;
    const Index id = (block >= q) + (block >= 2 * q) + (block >= 2 * q + k);
    block -= (id > 0) * q + (id > 1) * q + (id > 2) * k;
    w = args.weights[id];
    y = args.outputs[id];
    m = id < 2 ? AttentionQ4::kQuery : AttentionQ4::kKey;
  } else if constexpr (!FusedSwiGLU) {
    valid_rows = args;
  }
  const Index k = static_cast<Index>(wide_k);
  x += (blockIdx.x % TokenGroups) * Batch * k;
  y += (blockIdx.x % TokenGroups) * Batch * m;
  constexpr Index kSubElems = 16;
  constexpr Index kPhases = 32 / LogicalLanes;
  constexpr Index kSubsPerTile = LogicalLanes * TilesPerStage;
  constexpr Index kVectorsPerSub = kSubElems / 4;
  constexpr bool kCompact =
      (WType == core::GgmlType::kQ4_K && Batch >= 3 && RowsPerWave == 4 &&
       TilesPerStage == 2 && NarrowIndex) ||
      (Batch == 8 && TilesPerStage == 1 && WType == core::GgmlType::kQ5_K);
  constexpr Index kStride = kSubElems + (kCompact ? 0 : 4);
  constexpr Index kTileStride = kSubsPerTile * kStride;
  constexpr bool kHasOffset =
      WType == core::GgmlType::kQ4_K || WType == core::GgmlType::kQ5_K;
  __shared__ float staged_x[Batch * kTileStride];
  // Affine formats use the same activation sum for every output row.
  // Compute it once during staging, in the decode GEMV's left-to-right order.
  __shared__ float staged_sums[kHasOffset ? Batch * kSubsPerTile : 1];

  const Index lane = threadIdx.x % LogicalLanes;
  const Index warp_id = threadIdx.x / LogicalLanes;
  const Index row_base =
      ((block * WavesPerBlock * kPhases) + warp_id) * RowsPerWave;
  const Index num_sub = k / kSubElems;
  const Index row_bytes = QuantRowBytes(WType, k);
  float sums[kPhases][RowsPerWave][Batch] = {};

  for (Index tile_base = 0; tile_base < num_sub;
       tile_base += 32 * TilesPerStage) {
#pragma unroll
    for (Index phase = 0; phase < kPhases; ++phase) {
      // One thread stages a whole (token, sub-block) so it can accumulate that
      // sub-block's activation sum sequentially while it has the values.
      for (Index flat = threadIdx.x; flat < Batch * kSubsPerTile;
           flat += blockDim.x) {
        const Index token = flat / kSubsPerTile;
        const Index sub = flat % kSubsPerTile;
        const Index source_sub = tile_base + phase * LogicalLanes + sub;
        float* dst = staged_x + (token * kTileStride) + (sub * kStride);
        float total = 0.0F;
#pragma unroll
        for (Index vector = 0; vector < kVectorsPerSub; ++vector) {
          float4 value = {0.0F, 0.0F, 0.0F, 0.0F};
          if ((FullUniformTiles || source_sub < num_sub) &&
              (!Ragged || token < valid_rows)) {
            value = *reinterpret_cast<const float4*>(
                x + (token * k) + (source_sub * kSubElems) + (vector * 4));
          }
          // Compact staging removes per-sub-block padding. Both reads and
          // writes permute float4 groups; arithmetic is unchanged.
          const Index group = kCompact ? vector ^ ((sub >> 1U) & 3U) : vector;
          *reinterpret_cast<float4*>(dst + (group * 4)) = value;
          if constexpr (kHasOffset) {
            // Left to right, term by term, matching the GEMV's scalar loop.
            total += value.x;
            total += value.y;
            total += value.z;
            total += value.w;
          }
        }
        if constexpr (kHasOffset) {
          staged_sums[(token * kSubsPerTile) + sub] = total;
        }
      }
      SyncKQuantTile();

      for (Index tile = 0; tile < TilesPerStage; ++tile) {
        const Index slot = tile * 32 + lane;
        const Index sub = tile_base + phase * LogicalLanes + slot;
        if (FullUniformTiles || sub < num_sub) {
          QuantSub16 decoded[RowsPerWave];
#pragma unroll
          for (Index r = 0; r < RowsPerWave; ++r) {
            const Index row = row_base + r;
            const Index safe_row = row < m ? row : m - 1;
            if constexpr (FusedSwiGLU) {
              // Complete tiles only. The first half computes gate, the
              // second computes up for the same output channels.
              constexpr Index pairs = RowsPerWave / 2;
              const Index channel = row_base / 2 + r % pairs;
              DecodeCompactQ4(r < pairs ? w : args, channel * row_bytes, k, sub,
                              decoded[r]);
            } else if constexpr (CompactQ4) {
              DecodeCompactQ4(w, safe_row * row_bytes, k, sub, decoded[r]);
            } else {
              DecodeQuantSub16<NarrowIndex, UniformQ4>(
                  WType,
                  static_cast<const std::uint8_t*>(w) + (safe_row * row_bytes),
                  sub, decoded[r]);
            }
          }
          // Group independent token dots without reordering an output's sums.
#pragma unroll
          for (Index token_base = 0; token_base < Batch;
               token_base += TokensPerStep) {
            if constexpr (LogicalLanes == 16 ||
                          (RowsPerWave == 6 && HardwareWaveSize == 64 &&
                           ((Batch == 16 && (WType == core::GgmlType::kQ4_K ||
                                             WType == core::GgmlType::kQ5_K)) ||
                            (WType == core::GgmlType::kQ6_K &&
                             (Batch == 14 || Batch == 16))))) {
              // Bound live token loads to avoid spilling the output partials.
              // This fence preserves every dot and reduction order.
              __builtin_amdgcn_sched_barrier(0);
            }
            float dots[RowsPerWave][TokensPerStep] = {};
            if constexpr (FullUniformTiles || CompactQ4 ||
                          (RowsPerWave == 4 && NarrowIndex &&
                           ((WType == core::GgmlType::kQ5_K && Batch == 8 &&
                             TokensPerStep == 1) ||
                            (WType == core::GgmlType::kQ4_K && Batch == 4 &&
                             TilesPerStage == 2 && TokensPerStep == 4)))) {
              // Convert each row's four coefficients before its dependent FMAs.
              // This schedule helps batch-eight Q5 and batch-four Q4 FFNs;
              // each output retains the scalar dot product's accumulation
              // order.
#pragma unroll
              for (Index group = 0; group < kVectorsPerSub; ++group) {
#pragma unroll
                for (Index r = 0; r < RowsPerWave; ++r) {
                  const std::int8_t* q = decoded[r].q + group * 4;
                  const float q0 = static_cast<float>(q[0]);
                  const float q1 = static_cast<float>(q[1]);
                  const float q2 = static_cast<float>(q[2]);
                  const float q3 = static_cast<float>(q[3]);
#pragma unroll
                  for (Index local_token = 0; local_token < TokensPerStep;
                       ++local_token) {
                    const Index token = token_base + local_token;
                    const Index input_group =
                        kCompact ? group ^ ((slot >> 1U) & 3U) : group;
                    const float4 xv = *reinterpret_cast<const float4*>(
                        staged_x + token * kTileStride + slot * kStride +
                        input_group * 4);
                    // Alternating operand positions helps paired FMA issue on
                    // gfx1151 without changing products or accumulation order.
                    const bool swap = ((r ^ token) & 1U) != 0U;
                    dots[r][local_token] =
                        swap ? __builtin_fmaf(xv.x, q0, dots[r][local_token])
                             : __builtin_fmaf(q0, xv.x, dots[r][local_token]);
                    dots[r][local_token] =
                        swap ? __builtin_fmaf(xv.y, q1, dots[r][local_token])
                             : __builtin_fmaf(q1, xv.y, dots[r][local_token]);
                    dots[r][local_token] =
                        swap ? __builtin_fmaf(xv.z, q2, dots[r][local_token])
                             : __builtin_fmaf(q2, xv.z, dots[r][local_token]);
                    dots[r][local_token] =
                        swap ? __builtin_fmaf(xv.w, q3, dots[r][local_token])
                             : __builtin_fmaf(q3, xv.w, dots[r][local_token]);
                  }
                }
              }
            } else {
#pragma unroll
              for (Index group = 0; group < kVectorsPerSub; ++group) {
#pragma unroll
                for (Index local_token = 0; local_token < TokensPerStep;
                     ++local_token) {
                  const Index token = token_base + local_token;
                  const Index input_group =
                      kCompact ? group ^ ((slot >> 1U) & 3U) : group;
                  const float4 xv = *reinterpret_cast<const float4*>(
                      staged_x + (token * kTileStride) + (slot * kStride) +
                      (input_group * 4));
#pragma unroll
                  for (Index r = 0; r < RowsPerWave; ++r) {
                    const std::int8_t* q = decoded[r].q + (group * 4);
                    dots[r][local_token] += static_cast<float>(q[0]) * xv.x;
                    dots[r][local_token] += static_cast<float>(q[1]) * xv.y;
                    dots[r][local_token] += static_cast<float>(q[2]) * xv.z;
                    dots[r][local_token] += static_cast<float>(q[3]) * xv.w;
                  }
                }
              }
            }
#pragma unroll
            for (Index r = 0; r < RowsPerWave; ++r) {
#pragma unroll
              for (Index local_token = 0; local_token < TokensPerStep;
                   ++local_token) {
                const Index token = token_base + local_token;
                if constexpr (kHasOffset) {
                  sums[phase][r][token] +=
                      (decoded[r].scale * dots[r][local_token]) -
                      (decoded[r].offset *
                       staged_sums[(token * kSubsPerTile) + slot]);
                } else {
                  // Decode rounds the scaled dot before accumulating it. Keep
                  // contraction disabled only here; the dot above still uses
                  // its original FMAs. Symmetric formats need no activation
                  // sums.
#pragma clang fp contract(off)
                  const float contribution =
                      decoded[r].scale * dots[r][local_token];
                  sums[phase][r][token] += contribution;
                }
              }
            }
          }
        }
      }
      SyncKQuantTile();
    }
  }

  if constexpr (DistributedOutput) {
    static_assert(Batch == 4 || Batch == 5 || Batch == 8 || Batch == 9 ||
                  Batch == 14 || Batch == 16);
    constexpr Index kColumns = Batch <= 8 ? 8 : 16;
    constexpr Index kLanesPerToken = LogicalLanes / kColumns;
    float final[RowsPerWave];
#pragma unroll
    for (Index r = 0; r < RowsPerWave; ++r) {
      float values[kColumns] = {};
#pragma unroll
      for (Index token = 0; token < Batch; ++token) {
        values[token] = sums[0][r][token];
        if constexpr (kPhases == 2) {
          values[token] += sums[1][r][token];
        }
      }
      final[r] = ReduceKQuantColumns<kColumns, LogicalLanes / 2>(values);
    }
    const Index token = lane / kLanesPerToken;
    if (lane % kLanesPerToken == 0 && token < Batch &&
        (!Ragged || token < valid_rows)) {
      if constexpr (FusedSwiGLU) {
#pragma unroll
        for (Index r = 0; r < RowsPerWave / 2; ++r) {
          const Index row = row_base / 2 + r;
          const float gate = final[r];
          const float up = final[r + RowsPerWave / 2];
          y[token * m + row] = (gate / (1.0F + expf(-gate))) * up;
        }
      } else {
#pragma unroll
        for (Index r = 0; r < RowsPerWave; ++r) {
          const Index row = row_base + r;
          if (row < m) {
            y[token * m + row] = final[r];
          }
        }
      }
    }
  } else {
#pragma unroll
    for (Index r = 0; r < RowsPerWave; ++r) {
#pragma unroll
      for (Index token = 0; token < Batch; ++token) {
        if constexpr (kPhases == 2) {
          sums[0][r][token] += sums[1][r][token];
        }
        sums[0][r][token] =
            ReduceKQuantWave<LogicalLanes / 2>(sums[0][r][token]);
      }
    }
    if (lane == 0) {
#pragma unroll
      for (Index r = 0; r < RowsPerWave; ++r) {
        const Index row = row_base + r;
        if (row >= m) {
          continue;
        }
#pragma unroll
        for (Index token = 0; token < Batch; ++token) {
          if (!Ragged || token < valid_rows)
            y[(token * m) + row] = sums[0][r][token];
        }
      }
    }
  }
}

// Muse-Glimmer 1.5 uses two compact 19968 x 6656 FFN matrices.
// Each logical warp reduces two or three matching pairs of channels.
template<unsigned Batch, unsigned Groups = 1>
void CompactSwiGLU(const void* gate, const void* up, const float* x, float* y,
                   hipStream_t stream) {
  constexpr unsigned m = 19968, k = 6656;
  constexpr unsigned waves = Batch == 9 ? 16 : 8;
  constexpr unsigned rows = Batch == 16 ? 6 : 4;
  constexpr unsigned tiles = Batch == 4 ? 2 : 1;
  constexpr unsigned step = Batch == 4 || Batch == 16 ? 1 : Batch;
  constexpr unsigned channels = waves * (rows / 2);
  static_assert(m % channels == 0);
  SmallBatchKQuantExactFp32GEMMKernel<
      waves, Batch, rows, core::GgmlType::kQ4_K, tiles, Batch == 16 ? 6 : 4,
      Groups, true, step, 64, 32, true, true, false, true, tiles == 1, true>
      <<<Groups*(m / channels), waves * 32, 0, stream>>>(gate, x, y, m, k, up);
}

}  // namespace muse_glimmer::gufo_kernels

#endif  // MUSE_GLIMMER_GUFO_KERNELS_SMALL_BATCH_GEMM_HPP_
