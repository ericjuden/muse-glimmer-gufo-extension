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

// One workgroup transposes 16 tokens x 256 codes for contiguous WMMA
// loads. All 16 slots, including padding, are allocated and initialized.
__global__ void ActivationPanels(const I32x4* __restrict__ codes,
                                 const int* __restrict__ sums,
                                 I32x4* __restrict__ panel,
                                 float* __restrict__ panel_sums, int groups) {
  const int group = blockIdx.x, tile = blockIdx.y, t = threadIdx.x;
  const int row = t / 16, lane = t % 16;
  __shared__ I32x4 stage[16][17];
  stage[row][lane] = codes[((tile * 16 + row) * groups + group) * 16 + lane];
  __syncthreads();
  panel[(tile * groups + group) * 256 + t] = stage[lane][row];
  if (t < 128) {
    const int sum = sums[((tile * 16 + lane) * groups + group) * 8 + row];
    panel_sums[(tile * groups + group) * 128 + t] = float(sum);
  }
}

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
      const float d = float(b.d), mn = float(b.dmin) * (b.scales[4] & 63u);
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

// Q4_K encodes eight pairs of 6-bit factors across 12 bytes. Here all
// scales must equal 1 and all minimum factors must equal the first.
__global__ void CheckGroups(const Q4* blocks, unsigned count, int* invalid) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto& b = blocks[i];
  const unsigned m = b.scales[4] & 63u;
  bool bad = !isfinite(float(b.d)) || !isfinite(float(b.dmin));
#pragma unroll
  for (int j = 0; j < 4; ++j)
    bad |= b.scales[j] != 1 || b.scales[j + 4] != (m | ((m & 48) << 2)) ||
           b.scales[j + 8] != (1 | ((m & 15) << 4));
  if (__any(bad) && threadIdx.x % 32 == 0)
    atomicExch(invalid, 1);
}

void CheckShape(const GgufDeviceTensor& w) {
  if (!w.data || w.type != QuantType::kQ4_K || !w.rows || w.rows % 16 ||
      w.rows > 202048 ||
      (w.cols != 4096 && w.cols != 6656 && w.cols != 19968) ||
      w.row_bytes != w.cols / 256 * sizeof(Q4))
    throw std::invalid_argument("Muse-Glimmer W4A8: unsupported target matrix");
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
  native::DeviceBuffer status(sizeof(int));
  auto* invalid = static_cast<int*>(status.data());
  Check(hipMemsetAsync(invalid, 0, sizeof(int), stream), "clear W4A8 status");
  for (const auto& w : weights) {
    CheckShape(w);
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
  sums_.Resize(elements / 32 * sizeof(int));
  scales_.Resize(gguf_plan::kChunkRows * sizeof(float));
  panels_.Resize(elements);
  panel_sums_.Resize(elements / 32 * sizeof(float));
  // Padded projection launches can read unused rows. These never feed real
  // outputs.
  for (auto* b : {&packed_, &sums_, &scales_})
    Check(hipMemsetAsync(b->data(), 0, b->size(), stream),
          "clear W4A8 workspace");
}

void Workspace::Prepare(const float* in, std::size_t rows, std::size_t width,
                        hipStream_t stream) {
  if (!packed_.data() || !in || !rows || rows > gguf_plan::kChunkRows)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid activation buffer");
  auto launch = [&]<int K>() {
    quant<K><<<rows, 512, 0, stream>>>(
        in, static_cast<uint32_t*>(packed_.data()),
        static_cast<int*>(sums_.data()), static_cast<float*>(scales_.data()));
  };
  switch (width) {
    case 4096:
      launch.operator()<4096>();
      break;
    case 6656:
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
  if (rows >= kWmmaMinRows) {
    const auto groups = width / 256;
    const auto tiles = gguf_plan::PaddedRows(rows) / 16;
    ActivationPanels<<<dim3(groups, tiles), 256, 0, stream>>>(
        static_cast<const I32x4*>(packed_.data()),
        static_cast<const int*>(sums_.data()),
        static_cast<I32x4*>(panels_.data()),
        static_cast<float*>(panel_sums_.data()), static_cast<int>(groups));
    Check(hipGetLastError(), "transpose W4A8 panels");
  }
  rows_ = rows;
  width_ = width;
}

void Workspace::Project(const GgufDeviceTensor& w, float* out,
                        hipStream_t stream) const {
  CheckShape(w);
  if (!out || width_ != w.cols)
    throw std::invalid_argument("Muse-Glimmer W4A8: activation shape mismatch");
  if (rows_ >= kWmmaMinRows) {
    const int tiles = static_cast<int>(gguf_plan::PaddedRows(rows_) / 16);
    auto launch = [&]<int Tiles, int Rows = 16>(int count, int first) {
      constexpr int waves = Rows == 16 ? 8 : 32;
      Wmma<Tiles, Rows, waves>
          <<<dim3(w.rows / 16, count), 32 * waves, 0, stream>>>(
              static_cast<const Q4*>(w.data),
              static_cast<const I32x4*>(panels_.data()),
              static_cast<const float*>(panel_sums_.data()),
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
        static_cast<const int*>(sums_.data()),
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
