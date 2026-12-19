// SPDX-License-Identifier: MIT
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <algorithm>
#include <stdexcept>

#include "muse_glimmer/gguf/components.hpp"
#include "muse_glimmer/gguf/hip/w4a8.hpp"
#include "muse_glimmer/gguf/hip/w4a8_kernels.hpp"

namespace muse_glimmer::w4a8 {
namespace {
using native::Check;

// Shorter chunks use dot4. At eight or nine tokens use the WMMA tile
// with unused partials omitted and four independent groups of waves.
constexpr std::size_t kWmmaMinRows = 8;
using I32x4 = int __attribute__((ext_vector_type(4)));
using I32x8 = int __attribute__((ext_vector_type(8)));

// Each workgroup produces sixteen output channels for one or two 16-token
// tiles. Groups of eight waves cover the same eight slices of each 256-weight
// group as dot4's lanes. Keep its four interleaved FP32 sums per slice and
// the full XOR reduction order. A single integer sum over the whole group
// would change rounding between prefill and decode.
template<int Tiles, int Rows, int Waves>
__global__ __launch_bounds__(32 * Waves) void Wmma(
    const Q4* __restrict__ weights, const I32x4* __restrict__ panel,
    const float* __restrict__ panel_sums, const float* __restrict__ scales,
    float* __restrict__ out, int channels, int groups, int first_tile) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int column = lane % 16, half_id = lane / 16;
  const int row = blockIdx.x * 16 + column;
  const int tile = first_tile + blockIdx.y * Tiles;
  static_assert((Waves == 8 && Rows == 16) ||
                (Waves == 32 && Tiles == 1 && (Rows == 8 || Rows == 9)));
  constexpr int pairs = (Rows + 1) / 2;
  constexpr int parts = 32 / Waves;
  const int slice = wave % 8;
  const int packet = (slice / 2) * 4 + slice % 2;
  float acc[Tiles][parts][pairs] = {};
  for (int base = wave / 8; base < groups; base += 4) {
#pragma unroll
    for (int u = 0; u < parts; ++u) {
      const int g = base + u;
      if (g >= groups)
        continue;
      const auto& b = weights[row * groups + g];
      const I32x4 w = reinterpret_cast<const I32x4*>(b.qs)[slice];
      const float d = float(b.d) * (b.scales[0] & 63u);
      const float mn = float(b.dmin) * (b.scales[4] & 63u);
#pragma unroll
      for (int t = 0; t < Tiles; ++t) {
        const int group = (tile + t) * groups + g;
        const int off = (group * 16 + packet) * 16 + column;
        const float sum = panel_sums[(group * 8 + slice) * 16 + column];
        // Duplicate the operands in the two halves of a wave. Each
        // half returns the even or odd token rows of the 16x16 tile.
        I32x8 z = {};
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, panel[off], false, w & 0x0f0f0f0f, z, false);
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, panel[off + 32], false, (w >> 4) & 0x0f0f0f0f, z, false);
#pragma unroll
        for (int i = 0; i < pairs; ++i)
          acc[t][u][i] +=
              float(z[i]) * d - __shfl(sum, 2 * i + half_id, 16) * mn;
      }
    }
  }
  __shared__ float partial[Waves][Tiles][pairs][32];
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
#pragma unroll
    for (int i = 0; i < pairs; ++i) {
      if constexpr (parts == 4)
        partial[wave][t][i][lane] =
            (acc[t][0][i] + acc[t][2][i]) + (acc[t][1][i] + acc[t][3][i]);
      else
        partial[wave][t][i][lane] = acc[t][0][i];
    }
  }
  __syncthreads();
  if (wave >= pairs)
    return;
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
    float sums[Waves];
#pragma unroll
    for (int j = 0; j < Waves; ++j)
      sums[j] = partial[j][t][wave][lane];
#pragma unroll
    for (int offset = Waves / 2; offset; offset /= 2) {
#pragma unroll
      for (int j = 0; j < offset; ++j)
        sums[j] += sums[j + offset];
    }
    const int token = (tile + t) * 16 + 2 * wave + half_id;
    if (Rows == 16 || token < Rows)
      out[token * channels + row] = sums[0] * scales[token];
  }
}

// Q4_K packs eight pairs of 6-bit factors into 12 bytes. All eight
// pairs must agree. The scale factor can differ from one in UD-Q4_K_XL.
__global__ void CheckGroups(const Q4* blocks, unsigned count, int* invalid) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto& b = blocks[i];
  const unsigned s = b.scales[0] & 63u, m = b.scales[4] & 63u;
  bool bad = !isfinite(float(b.d)) || !isfinite(float(b.dmin));
#pragma unroll
  for (int j = 0; j < 4; ++j)
    bad |= b.scales[j] != (s | ((s & 48) << 2)) ||
           b.scales[j + 4] != (m | ((m & 48) << 2)) ||
           b.scales[j + 8] != ((s & 15) | ((m & 15) << 4));
  if (__any(bad) && threadIdx.x % 32 == 0)
    atomicExch(invalid, 1);
}

bool CanCheckGroups(const GgufDeviceTensor& w) {
  // The drafter's feature projection is wider than the target. It uses
  // the same scan for FP32, never the W4A8 activation workspace.
  return w.data && w.type == QuantType::kQ4_K && w.rows && w.rows % 16 == 0 &&
         w.rows <= 202048 &&
         (w.cols == 4096 || w.cols == 6656 || w.cols == 19968 ||
          w.cols == 33280) &&
         w.row_bytes == w.cols / 256 * sizeof(Q4);
}
}  // namespace

bool IsUniformCandidate(const GgufFiles& files) {
  if (files.config.train_context != gguf::kContext15)
    return false;
  try {
    RequireOfficialConfig(files.config);
  } catch (const std::invalid_argument&) {
    return false;
  }
  std::size_t matrices = 0;
  for (const auto& t : files.tensors) {
    if (IsVectorRole(t.role))
      continue;
    if (t.type != QuantType::kQ4_K)
      return false;
    ++matrices;
  }
  return matrices == 418;
}

bool HasUniformGroups(std::span<const GgufDeviceTensor> weights,
                      hipStream_t stream) {
  if (weights.empty())
    return false;
  for (const auto& w : weights)
    if (!CanCheckGroups(w))
      return false;
  native::DeviceBuffer status(sizeof(int));
  auto* invalid = static_cast<int*>(status.data());
  Check(hipMemsetAsync(invalid, 0, sizeof(int), stream), "clear W4A8 status");
  for (const auto& w : weights) {
    const unsigned count = static_cast<unsigned>(w.rows * (w.cols / 256));
    CheckGroups<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const Q4*>(w.data), count, invalid);
    Check(hipGetLastError(), "check W4A8 groups");
  }
  int bad = 0;
  Check(
      hipMemcpyAsync(&bad, invalid, sizeof(int), hipMemcpyDeviceToHost, stream),
      "read W4A8 status");
  Check(hipStreamSynchronize(stream), "wait for W4A8 validation");
  return bad == 0;
}

void Workspace::Allocate(hipStream_t stream) {
  constexpr auto elements = gguf_plan::kChunkRows * kMaxWidth;
  packed_.Resize(elements);
  sums_.Resize(elements / 32 * sizeof(float));
  scales_.Resize(gguf_plan::kChunkRows * sizeof(float));
  // Padded projection launches can read unused rows. These never feed real
  // outputs.
  for (auto* b : {&packed_, &sums_, &scales_})
    Check(hipMemsetAsync(b->data(), 0, b->size(), stream),
          "clear W4A8 workspace");
}

void Workspace::Prepare(const float* in, std::size_t rows, std::size_t width,
                        hipStream_t stream, const float* norm_weight,
                        float eps) {
  if (!packed_.data() || !in || !rows || rows > gguf_plan::kChunkRows)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid activation buffer");
  if (norm_weight && (width != 6656 || !(eps > 0.F)))
    throw std::invalid_argument(
        "Muse-Glimmer W4A8: invalid RMS shape or epsilon");
  auto launch = [&]<int K, int T = 512, bool Normalize = false>() {
    quant<K, T, Normalize><<<rows, T, 0, stream>>>(
        in, static_cast<uint32_t*>(packed_.data()),
        static_cast<float*>(sums_.data()), static_cast<float*>(scales_.data()),
        rows >= kWmmaMinRows, norm_weight, eps);
  };
  switch (width) {
    case 4096:
      launch.operator()<4096>();
      break;
    case 6656:
      if (norm_weight)
        launch.operator()<6656, 256, true>();
      else
        launch.operator()<6656>();
      break;
    case 19968:
      launch.operator()<19968>();
      break;
    default:
      throw std::invalid_argument(
          "Muse-Glimmer W4A8: invalid activation width");
  }
  Check(hipGetLastError(), "pack W4A8 activations");
  rows_ = rows;
  width_ = width;
}

void Workspace::Project(const GgufDeviceTensor& w, float* out,
                        hipStream_t stream) const {
  if (!CanCheckGroups(w) || w.cols > kMaxWidth)
    throw std::invalid_argument("Muse-Glimmer W4A8: unsupported target matrix");
  if (!out || width_ != w.cols)
    throw std::invalid_argument("Muse-Glimmer W4A8: activation shape mismatch");
  if (rows_ >= kWmmaMinRows) {
    const int tiles = static_cast<int>(gguf_plan::PaddedRows(rows_) / 16);
    auto launch = [&]<int Tiles, int Rows = 16>(int count, int first) {
      constexpr int waves = Rows == 16 ? 8 : 32;
      Wmma<Tiles, Rows, waves>
          <<<dim3(w.rows / 16, count), 32 * waves, 0, stream>>>(
              static_cast<const Q4*>(w.data),
              static_cast<const I32x4*>(packed_.data()),
              static_cast<const float*>(sums_.data()),
              static_cast<const float*>(scales_.data()), out,
              static_cast<int>(w.rows), static_cast<int>(width_ / 256), first);
      Check(hipGetLastError(), "W4A8 WMMA projection");
    };
    if (rows_ == 8)
      launch.operator()<1, 8>(1, 0);
    else if (rows_ == 9)
      launch.operator()<1, 9>(1, 0);
    else {
      if (tiles >= 2)
        launch.operator()<2>(tiles / 2, 0);
      if (tiles % 2)
        launch.operator()<1>(1, tiles - 1);
    }
    return;
  }
  auto launch = [&]<int B, int R>() {
    dot<B, R><<<w.rows / (4 * R), 128, 0, stream>>>(
        static_cast<const Q4*>(w.data),
        static_cast<const uint32_t*>(packed_.data()),
        static_cast<const float*>(sums_.data()),
        static_cast<const float*>(scales_.data()), out,
        static_cast<int>(w.rows), static_cast<int>(w.cols));
  };
  switch (gguf_plan::LaunchWidth(rows_, true, true, w.type)) {
    case 1:
      launch.operator()<1, 1>();
      break;
    case 4:
      launch.operator()<4, 1>();
      break;
    case 5:
      launch.operator()<5, 1>();
      break;
    case 8:
      launch.operator()<8, 2>();
      break;
    default:
      throw std::logic_error("Muse-Glimmer W4A8: invalid launch width");
  }
  Check(hipGetLastError(), "W4A8 projection");
}
}  // namespace muse_glimmer::w4a8
